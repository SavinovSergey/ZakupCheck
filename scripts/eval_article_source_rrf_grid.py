#!/usr/bin/env python3
"""Dev-only grid for article-level RRF of the existing dense and BM25 rankings."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import article_rrf  # noqa: E402
from index.article_condition import article_metrics  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, atomic_json, eligible_rows  # noqa: E402

KS = (10, 30, 60, 100)
WEIGHTS = ((1, 1), (2, 1), (1, 2))
BASELINE = "k30_d1_b1"
METHOD = "rrf_summary_dense_bm25"


def name(k: int, dense_weight: int, bm25_weight: int) -> str:
    return f"k{k}_d{dense_weight}_b{bm25_weight}"


def configurations() -> tuple[tuple[int, int, int], ...]:
    return tuple((k, dense, bm25) for k in KS for dense, bm25 in WEIGHTS)


def fuse_sources(dense: list[str], bm25: list[str], *, k: int, dense_weight: int, bm25_weight: int) -> list[str]:
    """RRF over full unique article rankings, with deterministic article-id ties."""
    return article_rrf([dense, bm25], weights=[dense_weight, bm25_weight],
                       k=k, limit=len(set(dense) | set(bm25)))


def source_category(article: str, dense: list[str], bm25: list[str]) -> str:
    in_dense, in_bm25 = article in dense[:10], article in bm25[:10]
    if in_dense and in_bm25:
        return "both"
    if in_dense:
        return "dense_only"
    if in_bm25:
        return "bm25_only"
    return "neither"


def summarize(rows: list[dict], rankings: dict[str, dict[str, list[str]]]) -> dict:
    keys = [name(*config) for config in configurations()]
    groups = [row["case_group_id"] for row in rows]
    result = {}
    for key in keys:
        per_k = {}
        for cutoff in (3, 5, 10):
            values = [article_metrics(row["gold_articles"], rankings[row["case_id"]][key], k=cutoff)
                      for row in rows]
            per_k[str(cutoff)] = {
                "hit_count": int(sum(item["hit"] for item in values)),
                "recall": statistics.mean(item["recall"] for item in values),
                "ndcg": statistics.mean(item["ndcg"] for item in values),
                "all_hit_count": sum(item["recall"] == 1 for item in values),
            }
        changes = {"gained_gold": [], "lost_gold": [], "gained_non_gold": [],
                   "gold_gained_by_source": Counter(), "gold_lost_by_source": Counter()}
        for row in rows:
            case = rankings[row["case_id"]]
            gold = {f"art.{article}" for article in row["gold_articles"]}
            old, new = set(case[BASELINE][:10]), set(case[key][:10])
            gained, lost = sorted((new - old) & gold), sorted((old - new) & gold)
            changes["gained_non_gold"].extend({"case_id": row["case_id"], "article": article}
                                           for article in sorted((new - old) - gold))
            for article in gained:
                changes["gained_gold"].append({"case_id": row["case_id"], "article": article})
                changes["gold_gained_by_source"][source_category(article, case["dense"], case["bm25"])] += 1
            for article in lost:
                changes["lost_gold"].append({"case_id": row["case_id"], "article": article})
                changes["gold_lost_by_source"][source_category(article, case["dense"], case["bm25"])] += 1
        result[key] = {"at_k": per_k, "changes": {
            part: dict(value) if isinstance(value, Counter) else value
            for part, value in changes.items()}}
    # Selection fixed before inspecting results: top-10 Hit, Recall, NDCG;
    # then top-5 Hit, Recall, NDCG. Prefer the existing baseline on an exact tie.
    def selection_key(key: str) -> tuple:
        at_10, at_5 = result[key]["at_k"]["10"], result[key]["at_k"]["5"]
        return (at_10["hit_count"], at_10["recall"], at_10["ndcg"],
                at_5["hit_count"], at_5["recall"], at_5["ndcg"],
                key == BASELINE, -keys.index(key))

    winner = max(keys, key=selection_key)
    intervals = {}
    for key in keys:
        intervals[key] = {}
        for cutoff in (3, 5, 10):
            intervals[key][str(cutoff)] = {}
            for metric in ("hit", "recall", "ndcg"):
                old = [article_metrics(row["gold_articles"], rankings[row["case_id"]][BASELINE], k=cutoff)[metric]
                       for row in rows]
                new = [article_metrics(row["gold_articles"], rankings[row["case_id"]][key], k=cutoff)[metric]
                       for row in rows]
                ci = paired_group_bootstrap(old, new, groups, samples=5000, seed=20261008)
                intervals[key][str(cutoff)][metric] = [ci.mean_delta, ci.low, ci.high]
    diagnostics = {}
    for key in (BASELINE, "k10_d1_b1", "k30_d2_b1", "k100_d2_b1", "k30_d1_b2"):
        diagnostics[key] = {}
        for number in ("7", "8", "23", "33", "42"):
            article = f"art.{number}"
            gold_rows = [row for row in rows if number in row["gold_articles"]]
            non_gold_rows = [row for row in rows if number not in row["gold_articles"]]
            old_gold = {row["case_id"] for row in gold_rows if article in rankings[row["case_id"]][BASELINE][:10]}
            new_gold = {row["case_id"] for row in gold_rows if article in rankings[row["case_id"]][key][:10]}
            diagnostics[key][number] = {
                "gold_n": len(gold_rows), "gold_hit": len(new_gold),
                "non_gold_hit": sum(article in rankings[row["case_id"]][key][:10] for row in non_gold_rows),
                "gained_gold": sorted(new_gold - old_gold), "lost_gold": sorted(old_gold - new_gold),
            }
    return {"variants": result, "winner": winner, "intervals": intervals, "diagnostics": diagnostics}


def markdown_report(summary: dict) -> str:
    variants, winner = summary["variants"], summary["winner"]
    lines = [
        "# Сетка source-level RRF для поиска статей · dev/blind", "",
        "На 139 dev/blind-кейсах сравниваются 12 заранее заданных комбинаций `k ∈ {10,30,60,100}` и весов dense:BM25 `1:1`, `2:1`, `1:2`. Входные полные рейтинги статьи из прежнего `f1` не пересчитаны; меняется **только** последнее объединение dense и BM25. Оба рейтинга включают 84 уникальные действующие статьи. BM25 внутри себя по-прежнему объединяет структурные карточки и сводки с `k=30`, `1:1`. Holdout не использовался.", "",
        f"Исходный trace: gitignored `data/analysis/article7_facets_dev.json`; fingerprint `{summary['fingerprint']}`. Покейсовые новые рейтинги: gitignored `data/analysis/article_source_rrf_grid_dev.json`. Gold-статьи и `case_group_id` — локальный `data/analysis/article_condition_queries.jsonl`.", "",
        "Формула: `score(article) = w_dense/(k+rank_dense) + w_BM25/(k+rank_BM25)`. Ничьи разрешаются по `article_id`. Базовая конфигурация — `k30_d1_b1`, точно сверена с сохранённым рейтингом. Выбор до просмотра результата: Hit@10 → макро Recall@10 → NDCG@10 → Hit@5 → Recall@5 → NDCG@5; при полном равенстве остаётся baseline.", "",
        "## Все варианты", "",
        "| k | Веса dense:BM25 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | NDCG@10 | All-hit@10 | Новые / потерянные gold @10 | Новые статьи без gold @10 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d, b in configurations():
        key = name(k, d, b)
        data = variants[key]
        m = data["at_k"]
        c = data["changes"]
        marker = " **(выбор)**" if key == winner else ""
        lines.append(f"| {k} | {d}:{b}{marker} | {m['3']['hit_count']}/139 | {m['5']['hit_count']}/139 | "
                     f"{m['10']['hit_count']}/139 | {m['10']['recall']:.3f} | {m['10']['ndcg']:.3f} | "
                     f"{m['10']['all_hit_count']}/139 | +{len(c['gained_gold'])}/−{len(c['lost_gold'])} | "
                     f"{len(c['gained_non_gold'])} |")
    for cutoff in (3, 5, 10):
        lines += ["", f"### Порог @{cutoff}: Recall и NDCG", "",
                  "| Вариант | Recall | NDCG | ΔRecall к baseline, 95% group-bootstrap CI |",
                  "|---|---:|---:|---:|"]
        for k, d, b in configurations():
            key = name(k, d, b)
            at = variants[key]["at_k"][str(cutoff)]
            mean, low, high = summary["intervals"][key][str(cutoff)]["recall"]
            lines.append(f"| `{key}` | {at['recall']:.3f} | {at['ndcg']:.3f} | "
                         f"{mean:+.3f} [{low:+.3f}, {high:+.3f}] |")
    lines += ["", "## Что происходит с отдельными статьями", "",
              "Числа ниже — сколько раз статья оказалась в итоговом top-10 при наличии gold и без gold. Второе — прокси лишнего подъёма, не юридический false positive. Глобальный вес действует на все статьи, не только на диагностируемые промахи.", "",
              "| Вариант | Ст. 7 gold / без gold | Ст. 8 gold / без gold | Ст. 23 gold / без gold | Ст. 33 gold / без gold | Ст. 42 gold / без gold |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, data in summary["diagnostics"].items():
        lines.append("| `" + key + "` | " + " | ".join(
            f"{data[article]['gold_hit']}/{data[article]['gold_n']} · {data[article]['non_gold_hit']}"
            for article in ("7", "8", "23", "33", "42")) + " |")
    lines += ["", "`k30_d2_b1` возвращает две gold-ст. 33 и две gold-ст. 8, но теряет пять gold-ст. 42; "
              "в целом +7/−7 gold-вхождений. Для ст. 7 gold-попадания растут с 5 до 7, но появления без gold — с 16 до 31. "
              "`k30_d1_b2` возвращает два пограничных КТРУ-кейса ст. 23, но теряет шесть gold-ст. 33, "
              "девять gold-ст. 42 и три gold-ст. 7. `k10_d1_b1` возвращает два gold-кейса ст. 33, "
              "однако теряет семь gold-кейсов ст. 42 (пять из них из одного `case_group_id`). "
              "Следовательно, глобальная перенастройка RRF действительно меняет судьбу сильного одиночного сигнала, "
              "но на dev не даёт чистого выигрыша.", ""]
    chosen = variants[winner]
    baseline = variants[BASELINE]
    changes = chosen["changes"]
    lines += ["", "## Выбор и изменения", "",
              f"По зафиксированному правилу выбран `{winner}`. Hit@10 {baseline['at_k']['10']['hit_count']}/139 → "
              f"{chosen['at_k']['10']['hit_count']}/139, Recall@10 {baseline['at_k']['10']['recall']:.3f} → "
              f"{chosen['at_k']['10']['recall']:.3f}, NDCG@10 {baseline['at_k']['10']['ndcg']:.3f} → "
              f"{chosen['at_k']['10']['ndcg']:.3f}. All-hit@10 {baseline['at_k']['10']['all_hit_count']}/139 → "
              f"{chosen['at_k']['10']['all_hit_count']}/139. Наблюдаемых новых/потерянных gold-вхождений: "
              f"+{len(changes['gained_gold'])}/−{len(changes['lost_gold'])}; новых вхождений статей без gold: "
              f"{len(changes['gained_non_gold'])}. Последнее — не доказанные юридические ложноположительные ответы.", "",
              "Источники новых gold-вхождений: " + (
                  ", ".join(f"{category}={count}" for category, count in sorted(changes["gold_gained_by_source"].items())) or "нет") + ".",
              "Источники потерянных gold-вхождений: " + (
                  ", ".join(f"{category}={count}" for category, count in sorted(changes["gold_lost_by_source"].items())) or "нет") + ".", "",
              "Покейсовые переходы gold @10:", "",
              "- Добавлены: " + (", ".join(f"{x['case_id']} ({x['article']})" for x in changes["gained_gold"]) or "нет"),
              "- Потеряны: " + (", ".join(f"{x['case_id']} ({x['article']})" for x in changes["lost_gold"]) or "нет"), "",
              "Малые различия на одном dev-наборе и 12 сравнений не дают независимого подтверждения выигрыша. Интервалы парные по `case_group_id`, seed `20261008`, 5000 bootstrap-выборок; они не корректируют множественное тестирование. Отдельное правило rescue по одному источнику здесь **не** применялось. После анализа нельзя донастраивать по holdout.", "",
              "Воспроизведение без моделей: `.venv/bin/python scripts/eval_article_source_rrf_grid.py`; `--report-only` читает локальный trace и пересобирает отчёт.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--source-trace", type=Path, default=ANALYSIS / "article7_facets_dev.json")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article_source_rrf_grid_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article_source_rrf_grid_dev.md")
    args = parser.parse_args()
    rows = eligible_rows(args.queries, "dev")
    source = json.loads(args.source_trace.read_text(encoding="utf-8"))
    if len(rows) != 139 or len(source["rankings"]) != 2 * len(rows):
        raise ValueError("expected all 139 dev cases with paired blind/raw source rankings")
    identity = {"source_fingerprint": source["fingerprint"], "k": list(KS),
                "weights": [list(pair) for pair in WEIGHTS], "split": "dev", "query": "blind"}
    if args.report_only:
        trace = json.loads(args.out.read_text(encoding="utf-8"))
        if trace["fingerprint"] != identity:
            raise ValueError("grid trace fingerprint mismatch")
        rankings = trace["rankings"]
    else:
        rankings = {}
        for row in rows:
            case_id = row["case_id"]
            old = source["rankings"][f"{case_id}:blind"]["f1"]
            dense, bm25 = old["summary.dense"], old["bm25"]
            if len(dense) != len(bm25) or len(set(dense)) != len(dense) or set(dense) != set(bm25):
                raise ValueError(f"non-comparable source rankings: {case_id}")
            case = {"dense": dense, "bm25": bm25}
            for k, d, b in configurations():
                case[name(k, d, b)] = fuse_sources(dense, bm25, k=k, dense_weight=d, bm25_weight=b)
            if case[BASELINE] != old[METHOD]:
                raise ValueError(f"baseline RRF mismatch: {case_id}")
            rankings[case_id] = case
        atomic_json(args.out, {"fingerprint": identity, "rankings": rankings})
    summary = summarize(rows, rankings)
    summary["fingerprint"] = source["fingerprint"]["cards"]["f1"]
    args.report.write_text(markdown_report(summary), encoding="utf-8")
    print("winner", summary["winner"])
    for key in (BASELINE, summary["winner"]):
        item = summary["variants"][key]
        print(key, item["at_k"]["10"], "gold changes", len(item["changes"]["gained_gold"]), len(item["changes"]["lost_gold"]))


if __name__ == "__main__":
    main()
