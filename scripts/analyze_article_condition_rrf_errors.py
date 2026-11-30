#!/usr/bin/env python3
"""Offline error audit of the exploratory summary.dense + BM25 article RRF.

Only aggregate findings go to stdout; case-level diagnostics stay in data/analysis.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.article_cards import article_rrf  # noqa: E402

ANALYSIS = ROOT / "data/analysis"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def best_rank(ranking: list[str], gold: set[str]) -> int | None:
    return next((i for i, article in enumerate(ranking, 1) if article in gold), None)


def rank_band(rank: int | None) -> str:
    if rank is None:
        return "absent"
    if rank <= 10:
        return "1–10"
    if rank <= 20:
        return "11–20"
    if rank <= 50:
        return "21–50"
    return "51–84"


def interleave(left: list[str], right: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for pair in zip(left, right, strict=True):
        for article in pair:
            if article not in seen:
                result.append(article)
                seen.add(article)
    return result


def main() -> None:
    rows = sorted((row for row in read_jsonl(ANALYSIS / "article_condition_queries.jsonl")
                   if row["split"] == "dev"), key=lambda row: row["case_id"])
    state = json.loads((ANALYSIS / "article_condition_v6_dev_state.json").read_text(encoding="utf-8"))
    if len(rows) != 139 or state["fingerprint"]["query_version"] != "article-condition-word-boundaries-v6":
        raise ValueError("unexpected dev split or stale ranking state")
    results = []
    for row in rows:
        gold = {article if article.startswith("art.") else f"art.{article}"
                for article in row["gold_articles"]}
        variants = {}
        for variant in ("blind", "raw"):
            cached = state["rows"][f"{row['case_id']}:{variant}"]
            rankings = cached["rankings"]
            fused = source_fusion(rankings["summary.dense"], rankings["bm25"])
            ranks = {method: {article: ranking.index(article) + 1 if article in ranking else None
                              for article in sorted(gold)}
                     for method, ranking in {**rankings, "summary_dense_bm25_rrf": fused}.items()}
            variants[variant] = {
                "metrics": {method: article_metrics(sorted(gold), ranking)
                            for method, ranking in {**rankings, "summary_dense_bm25_rrf": fused}.items()},
                "best_ranks": {method: best_rank(ranking, gold)
                               for method, ranking in {**rankings, "summary_dense_bm25_rrf": fused}.items()},
                "gold_ranks": ranks,
                "top10": fused[:10],
                "top20": fused[:20],
                "source_top10": {method: rankings[method][:10] for method in ("summary.dense", "bm25")},
            }
        results.append({"case_id": row["case_id"], "case_group_id": row["case_group_id"],
                        "gold_articles": sorted(gold), "citation_group": row["citation_group"],
                        "blind_truncated": row["blind_truncated"], "raw_truncated": row["raw_truncated"],
                        "variants": variants})
    path = ANALYSIS / "article_condition_v6_summary_dense_bm25_error_audit.json"
    path.write_text(json.dumps({"fingerprint": state["fingerprint"], "cases": results},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    blind = [item["variants"]["blind"] for item in results]
    old = [item["metrics"]["rrf"] for item in blind]
    new = [item["metrics"]["summary_dense_bm25_rrf"] for item in blind]
    misses = [(row, item) for row, item in zip(results, blind, strict=True)
              if not item["metrics"]["summary_dense_bm25_rrf"]["hit"]]
    original = {row["case_id"]: row for row in rows}
    trial_scores: dict[str, list[float]] = collections.defaultdict(list)
    for row in rows:
        rankings = state["rows"][f"{row['case_id']}:blind"]["rankings"]
        left, right = rankings["summary.dense"], rankings["bm25"]
        trials = {
            "rrf_1_1": source_fusion(left, right),
            "rrf_2_1": article_rrf([left, right], weights=[2, 1], k=30, limit=84),
            "rrf_1_2": article_rrf([left, right], weights=[1, 2], k=30, limit=84),
            "interleave_dense_first": interleave(left, right),
            "interleave_bm25_first": interleave(right, left),
        }
        for name, ranking in trials.items():
            trial_scores[name].append(article_metrics(row["gold_articles"], ranking)["hit"])
    gains = [row["case_id"] for row, item in zip(results, blind, strict=True)
             if item["metrics"]["summary_dense_bm25_rrf"]["hit"] and not item["metrics"]["rrf"]["hit"]]
    losses = [row["case_id"] for row, item in zip(results, blind, strict=True)
              if item["metrics"]["rrf"]["hit"] and not item["metrics"]["summary_dense_bm25_rrf"]["hit"]]
    summary = {
        "n": len(results), "hit_old": int(sum(item["hit"] for item in old)),
        "hit_new": int(sum(item["hit"] for item in new)), "misses": len(misses),
        "distinct_blind_queries": len({row["blind_query"] for row in rows}),
        "distinct_missed_queries": len({original[row["case_id"]]["blind_query"] for row, _ in misses}),
        "gains": gains, "losses": losses,
        "exploratory_hit_counts": {name: int(sum(values)) for name, values in trial_scores.items()},
        "miss_rank_bands": dict(collections.Counter(rank_band(item["best_ranks"]["summary_dense_bm25_rrf"])
                                                    for _, item in misses)),
        "miss_source_top10": dict(collections.Counter(
            "both" if item["best_ranks"]["summary.dense"] <= 10 and item["best_ranks"]["bm25"] <= 10
            else "dense_only" if item["best_ranks"]["summary.dense"] <= 10
            else "bm25_only" if item["best_ranks"]["bm25"] <= 10 else "neither"
            for _, item in misses)),
        "miss_citation_groups": dict(collections.Counter(row["citation_group"] for row, _ in misses)),
        "miss_truncated": sum(row["blind_truncated"] for row, _ in misses),
        "multi_gold_cases": sum(len(row["gold_articles"]) > 1 for row in results),
        "multi_gold_any_hit": sum(len(row["gold_articles"]) > 1 and item["metrics"]["summary_dense_bm25_rrf"]["hit"]
                                  for row, item in zip(results, blind, strict=True)),
        "multi_gold_all_hit": sum(len(row["gold_articles"]) > 1 and item["metrics"]["summary_dense_bm25_rrf"]["recall"] == 1
                                  for row, item in zip(results, blind, strict=True)),
        "non_gold_top10_in_misses": dict(collections.Counter(article for row, item in misses
                                                              for article in item["top10"]
                                                              if article not in row["gold_articles"])),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
