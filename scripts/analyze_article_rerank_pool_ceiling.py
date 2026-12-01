#!/usr/bin/env python3
"""Oracle ceiling for reranking the current article-RRF top-15/top-20 pool."""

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

from index.article_condition import article_metrics  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, atomic_json, eligible_rows  # noqa: E402

STAGE = "verbatim_facet_dense"
METHOD = "rrf_summary_dense_bm25"


def oracle_order(pool: list[str], gold_articles: list[str]) -> list[str]:
    """Best binary-relevance ordering available to a reranker restricted to pool."""
    if len(pool) != len(set(pool)):
        raise ValueError("article candidate pool must be unique")
    gold = {item if item.startswith("art.") else f"art.{item}" for item in gold_articles}
    return [item for item in pool if item in gold] + [item for item in pool if item not in gold]


def analyze(rows: list[dict], rankings: dict, *, variant: str = "blind") -> dict:
    if not rows or len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("nonempty, unique case rows required")
    expected = {f"{row['case_id']}:{variant}" for row in rows}
    if not expected.issubset(rankings):
        raise ValueError("missing rankings for eligible cases")
    for row in rows:
        ranking = rankings[f"{row['case_id']}:{variant}"][STAGE][METHOD]
        if len(ranking) != 84 or len(set(ranking)) != 84:
            raise ValueError(f"expected a full unique 84-article ranking: {row['case_id']}")
    result: dict = {"n": len(rows), "case_groups": len({row["case_group_id"] for row in rows}),
                    "thresholds": {}, "cases": []}
    result["observed"] = {
        str(k): {metric: statistics.mean(
            article_metrics(row["gold_articles"],
                            rankings[f"{row['case_id']}:{variant}"][STAGE][METHOD], k=k)[metric]
            for row in rows) for metric in ("hit", "recall", "ndcg")}
        | {"hit_count": int(sum(article_metrics(
            row["gold_articles"], rankings[f"{row['case_id']}:{variant}"][STAGE][METHOD], k=k)["hit"]
            for row in rows))}
        for k in (3, 5, 10)
    }
    for limit in (10, 15, 20):
        entries = []
        for row in rows:
            ranking = rankings[f"{row['case_id']}:{variant}"][STAGE][METHOD]
            pool = ranking[:limit]
            gold = {item if item.startswith("art.") else f"art.{item}" for item in row["gold_articles"]}
            found = gold.intersection(pool)
            ideal = oracle_order(pool, row["gold_articles"])
            entries.append({"case_id": row["case_id"], "case_group_id": row["case_group_id"],
                            "gold": sorted(gold), "found": sorted(found),
                            "missing": sorted(gold - found),
                            "best_gold_rank": min(ranking.index(item) + 1 for item in gold),
                            "oracle": {str(k): article_metrics(row["gold_articles"], ideal, k=k)
                                       for k in (3, 5, 10)}})
        oracle = {str(k): {metric: statistics.mean(entry["oracle"][str(k)][metric] for entry in entries)
                            for metric in ("hit", "recall", "ndcg")}
                  | {"hit_count": int(sum(entry["oracle"][str(k)]["hit"] for entry in entries)),
                     "all_hit_count": int(sum(entry["oracle"][str(k)]["recall"] == 1 for entry in entries))}
                  for k in (3, 5, 10)}
        result["thresholds"][str(limit)] = {
            "oracle_final": oracle,
            "pool_gold_count": sum(len(entry["found"]) for entry in entries),
            "pool_gold_total": sum(len(entry["gold"]) for entry in entries),
            "hittable_case_ids": [entry["case_id"] for entry in entries if entry["found"]],
            "all_gold_in_pool_case_ids": [entry["case_id"] for entry in entries if not entry["missing"]],
            "missing_gold_articles": dict(sorted(Counter(item for entry in entries for item in entry["missing"]).items())),
        }
        if limit == 20:
            result["cases"] = entries
    base = set(result["thresholds"]["10"]["hittable_case_ids"])
    previous = base
    for limit in (15, 20):
        data = result["thresholds"][str(limit)]
        current = set(data["hittable_case_ids"])
        data["new_hit_vs_top10"] = sorted(current - base)
        data["new_hit_vs_previous_pool"] = sorted(current - previous)
        data["new_hit_group_count"] = len({row["case_group_id"] for row in rows if row["case_id"] in current - base})
        previous = current
    return result


def report(result: dict, *, corpus_sha256: str) -> str:
    t = result["thresholds"]
    lines = ["# Потолок реранкинга top-15 / top-20 после article RRF · dev/blind", "",
             "Текущий экспериментальный рейтинг: исходный текст ст. 23 + КТРУ-карточка только для dense "
             "(`verbatim_facet_dense`), article-level RRF `k=30`, `1:1`. 139 dev-кейсов; holdout не использовался. "
             "Пул состоит из разных статей, не чанков. Реранкер ниже **не запускался**: это oracle, который "
             "знает gold и ставит все присутствующие в пуле gold-статьи первыми. Следовательно, значения — "
             "верхняя граница, а не прогноз качества.", "",
             f"SHA-256 корпуса: `{corpus_sha256}`. Кейс-групп: {result['case_groups']}.", "",
             "## Верхняя граница финального top-10", "",
             "| Пул статей | Hit@10, максимум | Recall@10, максимум | NDCG@10, максимум | All-hit@10, максимум | Gold-статей в пуле |",
             "|---|---:|---:|---:|---:|---:|"]
    for limit in (10, 15, 20):
        data = t[str(limit)]
        m = data["oracle_final"]["10"]
        lines.append(f"| top-{limit} | {m['hit_count']}/{result['n']} | {m['recall']:.3f} | "
                     f"{m['ndcg']:.3f} | {m['all_hit_count']}/{result['n']} | "
                     f"{data['pool_gold_count']}/{data['pool_gold_total']} |")
    observed = result["observed"]
    lines += ["", "**Важно:** при пуле top-10 перестановка может улучшить NDCG@10, "
              "но не Hit@10 и не Recall@10: состав десяти финальных статей не изменится.", "",
              "## Фактический RRF до реранкинга", "",
              "| Финальный порог | Hit | Recall | NDCG |",
              "|---|---:|---:|---:|"]
    for cutoff in (3, 5, 10):
        m = observed[str(cutoff)]
        lines.append(f"| @{cutoff} | {m['hit_count']}/{result['n']} | {m['recall']:.3f} | {m['ndcg']:.3f} |")
    lines += ["", "Реранкинг даже того же top-10 может изменить порядок и тем самым повысить "
              "Hit/Recall@3 или @5 и NDCG@3/@5/@10. Это не гарантируется реальной моделью.", "",
              "## Верхняя граница для меньших порогов", "",
              "| Пул статей | Hit@3 | Recall@3 | NDCG@3 | Hit@5 | Recall@5 | NDCG@5 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for limit in (10, 15, 20):
        m3 = t[str(limit)]["oracle_final"]["3"]
        m5 = t[str(limit)]["oracle_final"]["5"]
        lines.append(f"| top-{limit} | {m3['hit_count']}/{result['n']} | {m3['recall']:.3f} | {m3['ndcg']:.3f} | "
                     f"{m5['hit_count']}/{result['n']} | {m5['recall']:.3f} | {m5['ndcg']:.3f} |")
    lines += ["", "## Где расширение пула может исправить текущий промах @10", ""]
    for limit in (15, 20):
        data = t[str(limit)]
        lines.append(f"- top-{limit}: {len(data['new_hit_vs_top10'])} дополнительных кейсов "
                     f"из {result['n'] - len(t['10']['hittable_case_ids'])} текущих промахов, "
                     f"{data['new_hit_group_count']} независимых групп; "
                     f"по сравнению с предыдущим пулом +{len(data['new_hit_vs_previous_pool'])}.")
    lines += ["", "## Что остаётся недостижимым", ""]
    for limit in (15, 20):
        data = t[str(limit)]
        missing_case_count = result["n"] - len(data["hittable_case_ids"])
        lines.append(f"- При top-{limit} ни одной gold-статьи в пуле нет в {missing_case_count} кейсах. "
                     f"Все gold найдены в пуле для {len(data['all_gold_in_pool_case_ids'])}/{result['n']} кейсов.")
        lines.append("  - Gold-статьи за границей пула: " + ", ".join(
            f"{article} — {count}" for article, count in sorted(data["missing_gold_articles"].items(),
                                                                  key=lambda item: (-item[1], item[0]))
        ) + ".")
    lines += ["", "Покейсовые ID, ранги и gold хранятся только в gitignored "
              "`data/analysis/article_rerank_pool_ceiling_dev.json`. Воспроизведение: "
              "`.venv/bin/python scripts/analyze_article_rerank_pool_ceiling.py`. "
              "Выбор размера пула по этим dev-результатам потребует отдельной проверки задержки и качества реального реранкера.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--trace", type=Path, default=ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--baseline-state", type=Path, default=ANALYSIS / "article_condition_v6_dev_state.json")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article_rerank_pool_ceiling_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article_rerank_pool_ceiling_dev.md")
    args = parser.parse_args()
    rows = eligible_rows(args.queries, "dev")
    if len(rows) != 139:
        raise ValueError("expected 139 dev cases")
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline_state.read_text(encoding="utf-8"))
    if trace["fingerprint"]["base"] != baseline["fingerprint"] or baseline["split"] != "dev":
        raise ValueError("stale or non-dev trace")
    if set(trace["rankings"]) != {f"{row['case_id']}:{variant}" for row in rows for variant in ("blind", "raw")}:
        raise ValueError("trace/query case mismatch")
    result = analyze(rows, trace["rankings"])
    result["fingerprint"] = trace["fingerprint"]
    atomic_json(args.out, result)
    args.report.write_text(report(result, corpus_sha256=baseline["fingerprint"]["corpus_sha256"]), encoding="utf-8")
    for limit in (10, 15, 20):
        data = result["thresholds"][str(limit)]
        print(limit, data["oracle_final"]["10"], "new hit vs @10", len(data.get("new_hit_vs_top10", [])))


if __name__ == "__main__":
    main()
