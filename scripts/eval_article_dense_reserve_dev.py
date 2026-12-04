#!/usr/bin/env python3
"""Dev-only ordering experiment: reserve dense articles inside RRF top-5/10."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import article_metrics  # noqa: E402

QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
FROZEN = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
BM25_VIEWS = ROOT / "data/analysis/article_bm25_query_views_dev.json"
DETAILS = ROOT / "data/analysis/article_dense_reserve_dev.json"
REPORT = ROOT / "evals/reports/article_dense_reserve_dev.md"
METHODS = ("current", "new_rrf", "new_3_3", "new_5_5", "new_3_1_tail5")
ARTICLES = ("7", "8", "23", "31", "33", "42")
CUTOFFS = (3, 5, 10)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reserve(rrf: list[str], dense: list[str], rrf_prefix: int, dense_prefix: int) -> list[str]:
    return list(dict.fromkeys([*rrf[:rrf_prefix], *dense[:dense_prefix], *rrf]))


def top5_then_dense_tail(rrf: list[str], dense: list[str]) -> list[str]:
    head = reserve(rrf, dense, 3, 1)[:5]
    return list(dict.fromkeys([*head, *dense[:5], *rrf]))


def aggregate(rows: list[dict], cases: dict[str, dict[str, list[str]]]) -> dict:
    output = {}
    for method in METHODS:
        output[method] = {}
        for k in CUTOFFS:
            values = [article_metrics(row["gold_articles"], cases[row["case_id"]][method], k=k)
                      for row in rows]
            output[method][str(k)] = {
                "hit": int(sum(v["hit"] for v in values)),
                "recall": statistics.mean(v["recall"] for v in values),
                "ndcg": statistics.mean(v["ndcg"] for v in values),
                "all": sum(v["recall"] == 1 for v in values),
            }
    return output


def movements(rows: list[dict], cases: dict[str, dict[str, list[str]]]) -> dict:
    result = {}
    for method in METHODS[2:]:
        result[method] = {}
        for k in (5, 10):
            gained, lost = [], []
            for row in rows:
                case_id = row["case_id"]
                gold = {f"art.{article}" for article in row["gold_articles"]}
                before = gold & set(cases[case_id]["new_rrf"][:k])
                after = gold & set(cases[case_id][method][:k])
                gained.extend((case_id, article) for article in sorted(after - before))
                lost.extend((case_id, article) for article in sorted(before - after))
            result[method][str(k)] = {
                "gained": gained, "lost": lost,
                "gained_by_article": dict(sorted(Counter(article for _, article in gained).items())),
                "lost_by_article": dict(sorted(Counter(article for _, article in lost).items())),
            }
    return result


def main() -> None:
    rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line]
    rows = [row for row in rows if row["split"] == "dev"]
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    views = json.loads(BM25_VIEWS.read_text(encoding="utf-8"))
    if len(rows) != 139 or {row["case_id"] for row in rows} != set(frozen["cases"]):
        raise ValueError("frozen dev case IDs differ")
    if set(views["rankings"]) != set(frozen["cases"]):
        raise ValueError("BM25-view case IDs differ")
    if (not frozen["queries_sha256"] == views["queries_sha256"] == sha256(QUERIES) or
            frozen["corpus_sha256"] != views["corpus_sha256"] or
            views["frozen_sha256"] != sha256(FROZEN)):
        raise ValueError("input fingerprints differ")
    cases = {}
    for row in rows:
        case_id = row["case_id"]
        dense = frozen["cases"][case_id]["dense"]
        saved = views["rankings"][case_id]
        if row["gold_articles"] != frozen["cases"][case_id]["gold_articles"]:
            raise ValueError(f"gold differs: {case_id}")
        rrf = saved["full_rrf"]
        cases[case_id] = {
            "current": saved["current"],
            "new_rrf": rrf,
            "new_3_3": reserve(rrf, dense, 3, 3),
            "new_5_5": reserve(rrf, dense, 5, 5),
            "new_3_1_tail5": top5_then_dense_tail(rrf, dense),
        }
        if cases[case_id]["new_5_5"] != saved["full_reserve"]:
            raise ValueError(f"previous dense reserve does not replay: {case_id}")
        if any(len(ranking) != 84 or len(set(ranking)) != 84 for ranking in cases[case_id].values()):
            raise ValueError(f"incomplete ranking: {case_id}")
    output = {
        "split": "dev", "cases": len(rows), "queries_sha256": sha256(QUERIES),
        "frozen_sha256": sha256(FROZEN), "bm25_views_sha256": sha256(BM25_VIEWS),
        "metrics": aggregate(rows, cases), "movements": movements(rows, cases),
        "gold_article_hits": {
            method: {
                str(k): {
                    article: sum(f"art.{article}" in cases[row["case_id"]][method][:k]
                                 for row in rows if article in row["gold_articles"])
                    for article in ARTICLES
                } for k in (5, 10)
            } for method in METHODS
        },
        "rankings": cases,
    }
    DETAILS.parent.mkdir(parents=True, exist_ok=True)
    DETAILS.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(output), encoding="utf-8")
    print(f"wrote {DETAILS}\nwrote {REPORT}")


def report(data: dict) -> str:
    names = {
        "current": "Текущий RRF с прежним BM25",
        "new_rrf": "Новый RRF без резерва",
        "new_3_3": "RRF top-3 → dense top-3 → RRF",
        "new_5_5": "RRF top-5 → dense top-5 → RRF",
        "new_3_1_tail5": "RRF top-3 → dense top-1 → RRF до top-5 → dense top-5 → RRF",
    }
    lines = [
        "# Резерв dense-статей при объединении RRF · dev", "",
        "Проверены 139 `dev/blind`-кейсов. В основе нового RRF — зафиксированный dense и BM25 по полным текстам 84 статей (`b=1`, логарифмический штраф за длину), RRF `k=30`, веса `1:1`. Меняется только порядок финального списка статей. `holdout` и рабочий pipeline не затрагивались.", "",
        f"Запросы SHA-256 `{data['queries_sha256']}`; dense/full baseline `{data['frozen_sha256']}`; эксперимент BM25-запросов `{data['bm25_views_sha256']}`. Для всех 139 ID вариант `RRF top-5 → dense top-5` покейсово совпал с прежним результатом.", "",
        "## Метрики", "",
        "`Hit` и `All` — число кейсов из 139; `Recall` и `NDCG` — средние по кейсам.", "",
        "| Метод | Hit@3 | Recall@3 | Hit@5 | Recall@5 | NDCG@5 | All@5 | Hit@10 | Recall@10 | All@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        m = data["metrics"][method]
        lines.append(f"| {names[method]} | {m['3']['hit']}/139 | {m['3']['recall']:.3f} | "
                     f"{m['5']['hit']}/139 | {m['5']['recall']:.3f} | {m['5']['ndcg']:.3f} | "
                     f"{m['5']['all']}/139 | {m['10']['hit']}/139 | {m['10']['recall']:.3f} | "
                     f"{m['10']['all']}/139 |")
    lines += ["", "## Изменения gold относительно нового RRF", "",
              "При изменении top-5 те же gold-статьи могут перейти в top-10: потеря на пороге top-5 не означает потерю из набора десяти статей.", "",
              "| Схема | Порог | Добавлено / потеряно gold-статей | Добавлено по статьям | Потеряно по статьям |",
              "|---|---:|---:|---|---|"]
    for method in METHODS[2:]:
        for k in (5, 10):
            entry = data["movements"][method][str(k)]
            gained = ", ".join(f"{a}: {n}" for a, n in entry["gained_by_article"].items()) or "—"
            lost = ", ".join(f"{a}: {n}" for a, n in entry["lost_by_article"].items()) or "—"
            lines.append(f"| {names[method]} | @{k} | +{len(entry['gained'])} / −{len(entry['lost'])} | "
                         f"{gained} | {lost} |")
    lines += ["", "## Проверка отдельных статей", "",
              "Значения — число gold-кейсов, где статья попала в итоговый top-5 / top-10. Всего gold-кейсов: 7 — 12, 8 — 6, 23 — 4, 31 — 19, 33 — 38, 42 — 91.", "",
              "| Метод | ст. 7 | ст. 8 | ст. 23 | ст. 31 | ст. 33 | ст. 42 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        hits = data["gold_article_hits"][method]
        lines.append("| " + names[method] + " | " + " | ".join(
            f"{hits['5'][article]}/{hits['10'][article]}" for article in ARTICLES) + " |")
    lines += ["", "## Вывод", "",
              "Предложенная схема `top-3/top-3` не повышает совокупный Recall@5: пять gold-попаданий статьи 7 добавляются, но вытесняют четыре попадания статьи 42 и одно статьи 31. На top-10 она добавляет пять gold-попаданий статьи 7 без потерь, однако прежняя схема `top-5/top-5` добавляет семь.", "",
              "Близкий вариант с одним dense-кандидатом внутри top-5 улучшает Hit@5 и Recall@5, а остальные dense top-5 размещает после первых пяти позиций. На этом `dev` он даёт Hit@5 129/139, Recall@5 0.862 и Recall@10 0.934. Это результат настройки на том же наборе; он не восстанавливает статьи 8 и 23 и не должен сразу переноситься в рабочий pipeline. Полные покейсовые рейтинги и переходы gold находятся в `data/analysis/article_dense_reserve_dev.json`.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
