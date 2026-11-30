#!/usr/bin/env python3
"""Offline comparative audit of summary dense, article-card BM25, and their RRF.

Only aggregates go to stdout. Case-level rankings stay in gitignored data/analysis.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import article_metrics, source_fusion  # noqa: E402

ANALYSIS = ROOT / "data/analysis"
METHODS = ("summary.dense", "bm25", "rrf_summary_dense_bm25")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def band(rank: int) -> str:
    if rank <= 10:
        return "1-10"
    if rank <= 20:
        return "11-20"
    if rank <= 50:
        return "21-50"
    return "51-84"


def audit(rows: list[dict], state: dict, variant: str) -> tuple[dict, list[dict]]:
    case_rows = []
    gold_support = Counter()
    for row in rows:
        rankings = state["rows"][f"{row['case_id']}:{variant}"]["rankings"]
        lists = {"summary.dense": rankings["summary.dense"], "bm25": rankings["bm25"],
                 "rrf_summary_dense_bm25": source_fusion(rankings["summary.dense"], rankings["bm25"])}
        gold = {article if article.startswith("art.") else f"art.{article}"
                for article in row["gold_articles"]}
        positions = {method: {article: ranking.index(article) + 1 for article in sorted(gold)}
                     for method, ranking in lists.items()}
        metrics = {method: article_metrics(sorted(gold), ranking) for method, ranking in lists.items()}
        for article in gold:
            gold_support[article] += 1
        case_rows.append({"case_id": row["case_id"], "case_group_id": row["case_group_id"],
                          "gold": sorted(gold), "citation_group": row["citation_group"],
                          "truncated": row[f"{variant}_truncated"],
                          "query_chars": len(row[f"{variant}_query"]),
                          "query": row[f"{variant}_query"],
                          "source_union50_size": len(set(lists["summary.dense"][:50]) | set(lists["bm25"][:50])),
                          "source_union50_hit": bool(gold & (set(lists["summary.dense"][:50])
                                                             | set(lists["bm25"][:50]))),
                          "methods": {method: {"hit": bool(metrics[method]["hit"]),
                                               "recall": metrics[method]["recall"],
                                               "ndcg": metrics[method]["ndcg"],
                                               "best_gold_rank": min(positions[method].values()),
                                               "gold_ranks": positions[method],
                                               "top1": ranking[0], "top10": ranking[:10]}
                                      for method, ranking in lists.items()}})
    summary = {"n": len(rows), "variant": variant, "gold_support": dict(sorted(gold_support.items())),
               "unique_queries": len({case["query"] for case in case_rows}),
               "source_union50_hit": sum(case["source_union50_hit"] for case in case_rows),
               "source_union50_mean_size": sum(case["source_union50_size"] for case in case_rows) / len(case_rows),
               "rrf_top50_hit": sum(case["methods"]["rrf_summary_dense_bm25"]["best_gold_rank"] <= 50
                                    for case in case_rows),
               "methods": {}}
    for method in METHODS:
        misses = [case for case in case_rows if not case["methods"][method]["hit"]]
        top1 = Counter((article, case["methods"][method]["top1"])
                       for case in misses for article in case["gold"])
        per_gold = Counter(article for case in case_rows for article in case["gold"]
                           if case["methods"][method]["gold_ranks"][article] > 10)
        summary["methods"][method] = {
            "hit": len(case_rows) - len(misses), "miss": len(misses),
            "recall": sum(case["methods"][method]["recall"] for case in case_rows) / len(case_rows),
            "ndcg": sum(case["methods"][method]["ndcg"] for case in case_rows) / len(case_rows),
            "unique_missed_queries": len({case["query"] for case in misses}),
            "miss_bands": dict(Counter(band(case["methods"][method]["best_gold_rank"]) for case in misses)),
            "miss_gold_articles": dict(Counter(article for case in misses for article in case["gold"])),
            "per_gold_article_misses": dict(sorted(per_gold.items())),
            "miss_top1": dict(Counter(case["methods"][method]["top1"] for case in misses).most_common(12)),
            "top_gold_to_top1": [{"gold": gold, "top1": top, "count": count}
                                 for (gold, top), count in top1.most_common(15)],
            "citation_group_misses": dict(Counter(case["citation_group"] for case in misses)),
            "truncated_misses": sum(case["truncated"] for case in misses),
        }
    outcomes = Counter((int(case["methods"]["summary.dense"]["hit"]),
                        int(case["methods"]["bm25"]["hit"]),
                        int(case["methods"]["rrf_summary_dense_bm25"]["hit"]))
                       for case in case_rows)
    summary["overlap"] = {"dense_bm25_rrf_" + "".join(map(str, key)): value
                          for key, value in sorted(outcomes.items())}
    summary["rrf_rescued"] = [case["case_id"] for case in case_rows
                               if case["methods"]["rrf_summary_dense_bm25"]["hit"]
                               and not case["methods"]["summary.dense"]["hit"]
                               and not case["methods"]["bm25"]["hit"]]
    summary["rrf_lost_both"] = [case["case_id"] for case in case_rows
                                 if not case["methods"]["rrf_summary_dense_bm25"]["hit"]
                                 and case["methods"]["summary.dense"]["hit"]
                                 and case["methods"]["bm25"]["hit"]]
    return summary, case_rows


def main() -> None:
    rows = sorted((row for row in read_jsonl(ANALYSIS / "article_condition_queries.jsonl")
                   if row["split"] == "dev"), key=lambda row: row["case_id"])
    state = json.loads((ANALYSIS / "article_condition_v6_dev_state.json").read_text(encoding="utf-8"))
    if len(rows) != 139 or state["fingerprint"]["query_version"] != "article-condition-word-boundaries-v6":
        raise ValueError("unexpected dev split or stale ranking state")
    summaries = {}
    cases = {}
    for variant in ("blind", "raw"):
        summaries[variant], cases[variant] = audit(rows, state, variant)
    detail = ANALYSIS / "article_condition_v6_source_error_audit.json"
    detail.write_text(json.dumps({"fingerprint": state["fingerprint"], "cases": cases},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    aggregate = ANALYSIS / "article_condition_v6_source_error_summary.json"
    aggregate.write_text(json.dumps({"fingerprint": state["fingerprint"], "summaries": summaries},
                                    ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
