#!/usr/bin/env python3
"""Detailed dev audit of article-7 facet f1, including source-isolation controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, eligible_rows  # noqa: E402

ARTICLE = "art.7"
VARIANTS = ("baseline", "dense_f1", "bm25_f1", "both_f1")


def f1_fusions(pair: dict) -> dict[str, list[str]]:
    """Hold one source fixed to isolate the f1 effect in article-level RRF."""
    base, f1 = pair["none"], pair["f1"]
    return {
        "baseline": source_fusion(base["summary.dense"], base["bm25"]),
        "dense_f1": source_fusion(f1["summary.dense"], base["bm25"]),
        "bm25_f1": source_fusion(base["summary.dense"], f1["bm25"]),
        "both_f1": source_fusion(f1["summary.dense"], f1["bm25"]),
    }


def summarize(rows: list[dict], rankings: dict, variant: str) -> dict:
    groups = [row["case_group_id"] for row in rows]
    metrics = {}
    for name in VARIANTS:
        per_k = {}
        for k in (3, 5, 10):
            values = [article_metrics(row["gold_articles"], rankings[f"{row['case_id']}:{variant}"][name], k=k)
                      for row in rows]
            per_k[str(k)] = {
                "hit_count": int(sum(value["hit"] for value in values)),
                "recall": statistics.mean(value["recall"] for value in values),
                "ndcg": statistics.mean(value["ndcg"] for value in values),
            }
            if k == 10 and name != "baseline":
                base = [article_metrics(row["gold_articles"], rankings[f"{row['case_id']}:{variant}"]["baseline"], k=10)
                        for row in rows]
                ci = paired_group_bootstrap(
                    [value["recall"] for value in base], [value["recall"] for value in values],
                    groups, samples=5000, seed=20261008,
                )
                per_k[str(k)]["recall_delta_ci95"] = [ci.low, ci.high]
        present_gold = [row for row in rows if "7" in row["gold_articles"] and
                        ARTICLE in rankings[f"{row['case_id']}:{variant}"][name][:10]]
        present_non_gold = [row for row in rows if "7" not in row["gold_articles"] and
                            ARTICLE in rankings[f"{row['case_id']}:{variant}"][name][:10]]
        added, lost = [], []
        for row in rows:
            key = f"{row['case_id']}:{variant}"
            gold = {f"art.{article}" for article in row["gold_articles"]}
            before = gold.intersection(rankings[key]["baseline"][:10])
            after = gold.intersection(rankings[key][name][:10])
            if after - before:
                added.append({"case_id": row["case_id"], "articles": sorted(after - before)})
            if before - after:
                lost.append({"case_id": row["case_id"], "articles": sorted(before - after)})
        metrics[name] = {
            "at_k": per_k,
            "article7_gold": len(present_gold),
            "article7_non_gold": len(present_non_gold),
            "article7_non_gold_groups": len({row["case_group_id"] for row in present_non_gold}),
            "added_gold": added, "lost_gold": lost,
        }
    return metrics


def markdown_report(rows: list[dict], trace: dict, rankings: dict, summary: dict) -> str:
    lines = [
        "# Статья 7: отдельная проверка карточки f1", "",
        "`f1` описывает **противоречащие друг другу сведения** о месте, сроке, результате работ или приёмке. К текущему baseline добавляется только эта поисковая карточка; исходный текст закона, запросы, другие карточки и формула RRF не меняются. Данные — 139 dev-кейсов, из них 12 с gold-ст. 7; holdout не использовался.", "",
        f"Входной trace: `data/analysis/article7_facets_dev.json`; SHA-256 baseline-карточек `{trace['fingerprint']['cards']['none']}`, карточек с f1 `{trace['fingerprint']['cards']['f1']}`; dense `{trace['fingerprint']['model']}`. Покейсовые запросы и полные рейтинги остаются локально в gitignored `data/analysis/`.", "",
        "## Изоляция источников", "",
        "Для одного и того же `f1` посчитаны четыре RRF-варианта: ни один источник не меняется, карточка только в dense, только в BM25, в обоих. Сначала каждый источник свёрнут в рейтинг уникальных статей; затем применяется прежний article-level RRF (`k=30`, `1:1`).", "",
    ]
    for variant in ("blind", "raw"):
        lines += [f"### {variant}", "",
                  "| Конфигурация | Hit@3 | Hit@5 | Hit@10 | Recall@10 | NDCG@10 | Ст. 7 при gold | Ст. 7 без gold (групп) | +gold/−gold @10 | 95% CI ΔRecall@10 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, item in summary[variant].items():
            m = item["at_k"]
            ci = m["10"].get("recall_delta_ci95")
            interval = "—" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            lines.append(f"| `{name}` | {m['3']['hit_count']}/139 | {m['5']['hit_count']}/139 | "
                         f"{m['10']['hit_count']}/139 | {m['10']['recall']:.3f} | {m['10']['ndcg']:.3f} | "
                         f"{item['article7_gold']}/12 | {item['article7_non_gold']}/127 ({item['article7_non_gold_groups']}) | "
                         f"+{len(item['added_gold'])}/−{len(item['lost_gold'])} | {interval} |")
        lines.append("")
    lines += ["## Ранги статьи 7 в 12 gold-кейсах · blind", "",
              "| Кейс | Dense baseline → f1 | BM25 baseline → f1 | RRF baseline → f1 |",
              "|---|---:|---:|---:|"]
    for row in rows:
        if "7" not in row["gold_articles"]:
            continue
        pair = trace["rankings"][f"{row['case_id']}:blind"]
        ranks = [f"{pair['none'][method].index(ARTICLE)+1} → {pair['f1'][method].index(ARTICLE)+1}"
                 for method in ("summary.dense", "bm25", "rrf_summary_dense_bm25")]
        lines.append(f"| `{row['case_id']}` | " + " | ".join(ranks) + " |")
    lines += ["", "## Аудит 16 подъёмов вне gold · blind", "",
              "Все 16 кейсов относятся к 11 `case_group_id`; шесть почти одинаковых доводов об оценке перечня нормативных актов образуют одну группу и ставят ст. 7 ровно на 10-е место. Их подтверждённая статья — 42. Среди остальных есть ограничения конкретными марками/узкими характеристиками (обычно gold 42), объединение несвязанных товаров (gold 8/33), а также две претензии об объективной неоднозначности или несовместимости условий (gold 33), где ст. 7 выглядит смыслово возможной, но не подтверждена разметкой данного довода. Поэтому 16 — число **потенциально лишних** подъёмов относительно gold, не число доказанных юридических ошибок.", "",
              "При новом подъёме ст. 7 вне gold ни в одном из 16 кейсов не исчезла другая gold-статья из top-10. Но одиночная `f1` всё же потеряла gold-ст. 8 в кейсе `202600111747001535`: она сместилась с ранга 10 на 11, тогда как сама ст. 7 осталась на 13-м. Значит потеря вызвана общей перестановкой BM25/RRF, а не прямым занятием слота статьёй 7. В этом многонормном кейсе другие gold-статьи остались, поэтому Hit@10 не снизился, но Recall@10 пострадал.", "",
              "## Вывод", "",
              "Четыре новых попадания статьи 7 в итоговый top-10 даёт только одновременное применение `f1` к dense и BM25: по отдельности ни один источник не проводит эти статьи через итоговый RRF top-10. Три из четырёх новых попаданий — однотипные противоречия о месте дорожных работ, четвёртое — разный порядок приёмки. На blind `both_f1` поднимает Hit@10 с 126/139 до 130/139 и Recall@10 с 0.866 до 0.892; парный 95% group-bootstrap CI прироста Recall@10 [+0.002, +0.057]. Но top-3 не улучшается (77→76), а ст. 7 без gold появляется в 16 кейсах. Это перспективная узкая поисковая подсказка, пока не основание для включения в production или проверки на holdout: нужен контроль числа карточек и юридический аудит неоднозначных подъёмов.", "",
              "Воспроизведение без модели: `.venv/bin/python scripts/analyze_article7_f1.py`.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--trace", type=Path, default=ANALYSIS / "article7_facets_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article7_f1_dev.md")
    args = parser.parse_args()
    rows = eligible_rows(args.queries, "dev")
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    if len(rows) != 139 or len(trace["rankings"]) != 2 * len(rows):
        raise ValueError("expected paired blind/raw rankings for all 139 dev cases")
    rankings = {key: f1_fusions(pair) for key, pair in trace["rankings"].items()}
    for key, pair in rankings.items():
        if pair["baseline"] != trace["rankings"][key]["none"]["rrf_summary_dense_bm25"]:
            raise ValueError(f"baseline RRF mismatch: {key}")
        if pair["both_f1"] != trace["rankings"][key]["f1"]["rrf_summary_dense_bm25"]:
            raise ValueError(f"f1 RRF mismatch: {key}")
    summary = {variant: summarize(rows, rankings, variant) for variant in ("blind", "raw")}
    args.report.write_text(markdown_report(rows, trace, rankings, summary), encoding="utf-8")
    for variant, data in summary.items():
        print(variant, [(name, item["at_k"]["10"]["hit_count"], item["article7_gold"],
                         item["article7_non_gold"]) for name, item in data.items()])


if __name__ == "__main__":
    main()
