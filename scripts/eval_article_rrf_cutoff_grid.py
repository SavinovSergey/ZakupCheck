#!/usr/bin/env python3
"""Dev-only sensitivity grid for final article RRF pool size and k.

Reuses frozen full article rankings; no model inference or holdout is needed.
Case-level results are written only under gitignored data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import article_rrf  # noqa: E402
from index.article_condition import article_metrics  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402

STAGE = "verbatim_facet_dense"
POOL_SIZES = (*range(10, 81, 10), 84)
RRF_KS = tuple(range(5, 61, 5))
FROZEN = (84, 30)


def gold_set(row: dict) -> set[str]:
    return {article if article.startswith("art.") else f"art.{article}"
            for article in row["gold_articles"]}


def fuse(dense: list[str], bm25: list[str], n: int, k: int) -> list[str]:
    """Truncate article rankings before the final equal-weight RRF."""
    if not 1 <= n <= len(dense) or len(dense) != len(bm25):
        raise ValueError("invalid pool size or mismatched rankings")
    if len(set(dense)) != len(dense) or set(dense) != set(bm25):
        raise ValueError("expected two rankings of the same distinct articles")
    return article_rrf([dense[:n], bm25[:n]], weights=[1, 1], k=k, limit=10)


def load_inputs(queries_path: Path, trace_path: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in queries_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != 189 or Counter(row["split"] for row in rows) != {"dev": 139, "holdout": 50}:
        raise ValueError("expected frozen 139-dev/50-holdout query file")
    rows = sorted((row for row in rows if row["split"] == "dev"), key=lambda row: row["case_id"])
    if len({row["case_id"] for row in rows}) != 139 or len({row["case_group_id"] for row in rows}) != 128:
        raise ValueError("dev IDs or case groups differ from the frozen split")
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    if trace["fingerprint"]["model"] != "Roflmax/bge-m3-russian-legal":
        raise ValueError("unexpected dense model in source trace")
    if len(trace["rankings"]) != 278:
        raise ValueError("expected blind and raw rankings for 139 dev cases")
    rankings = trace["rankings"]
    for row in rows:
        if not gold_set(row):
            raise ValueError(f"missing gold articles: {row['case_id']}")
        for variant in ("blind", "raw"):
            source = rankings[f"{row['case_id']}:{variant}"][STAGE]
            dense, bm25 = source["summary.dense"], source["bm25"]
            if len(dense) != 84 or len(bm25) != 84 or set(dense) != set(bm25):
                raise ValueError(f"expected 84 articles: {row['case_id']}:{variant}")
            if fuse(dense, bm25, *FROZEN) != source["rrf_summary_dense_bm25"][:10]:
                raise ValueError(f"frozen RRF mismatch: {row['case_id']}:{variant}")
    return rows, rankings


def evaluate_variant(rows: list[dict], rankings: dict, variant: str) -> dict:
    """Compute complete grid plus local case-level top-10 for error tracing."""
    cases = {}
    for row in rows:
        source = rankings[f"{row['case_id']}:{variant}"][STAGE]
        dense, bm25 = source["summary.dense"], source["bm25"]
        cases[row["case_id"]] = {
            "gold": sorted(gold_set(row)),
            "top10": {str(n): {str(k): fuse(dense, bm25, n, k) for k in RRF_KS}
                      for n in POOL_SIZES},
            "union_size": {str(n): len(set(dense[:n]) | set(bm25[:n])) for n in POOL_SIZES},
        }
    grid = {}
    for n in POOL_SIZES:
        grid[str(n)] = {}
        previous_n = POOL_SIZES[POOL_SIZES.index(n) - 1] if n != POOL_SIZES[0] else None
        for k in RRF_KS:
            scores = [article_metrics(row["gold_articles"],
                      cases[row["case_id"]]["top10"][str(n)][str(k)])
                      for row in rows]
            gold_entered = gold_exited = hit_gained = hit_lost = identical = 0
            lost_articles: Counter[str] = Counter()
            for row in rows:
                case = cases[row["case_id"]]
                gold = set(case["gold"])
                current = set(case["top10"][str(n)][str(k)])
                frozen = case["top10"][str(FROZEN[0])][str(FROZEN[1])]
                identical += case["top10"][str(n)][str(k)] == frozen
                if previous_n is None:
                    continue
                previous = set(case["top10"][str(previous_n)][str(k)])
                entered = gold & (current - previous)
                exited = gold & (previous - current)
                gold_entered += len(entered)
                gold_exited += len(exited)
                lost_articles.update(exited)
                hit_gained += bool(gold & current) and not bool(gold & previous)
                hit_lost += bool(gold & previous) and not bool(gold & current)
            grid[str(n)][str(k)] = {
                "hit_count": int(sum(score["hit"] for score in scores)),
                "recall": statistics.mean(score["recall"] for score in scores),
                "ndcg": statistics.mean(score["ndcg"] for score in scores),
                "all_hit_count": sum(score["recall"] == 1 for score in scores),
                "mean_union_size": statistics.mean(case["union_size"][str(n)] for case in cases.values()),
                "identical_top10_to_frozen": identical,
                "vs_previous_n": {"gold_entered": gold_entered, "gold_exited": gold_exited,
                                  "hit_gained": hit_gained, "hit_lost": hit_lost,
                                  "exited_articles": dict(sorted(lost_articles.items()))},
            }
    groups = [row["case_group_id"] for row in rows]
    frozen_scores = [article_metrics(row["gold_articles"],
                     cases[row["case_id"]]["top10"]["84"]["30"])
                     for row in rows]
    intervals = {}
    for n, k in ((20, 5), (20, 30), (40, 15), (50, 30), (60, 30), (84, 20), (84, 35)):
        candidate = [article_metrics(row["gold_articles"],
                     cases[row["case_id"]]["top10"][str(n)][str(k)])
                     for row in rows]
        intervals[f"N{n}_k{k}"] = {}
        for metric in ("hit", "recall"):
            ci = paired_group_bootstrap(
                [score[metric] for score in frozen_scores],
                [score[metric] for score in candidate], groups,
                samples=5000, seed=20261008,
            )
            intervals[f"N{n}_k{k}"][metric] = {
                "delta": ci.mean_delta, "low": ci.low, "high": ci.high,
            }
    return {"grid": grid, "intervals_vs_frozen": intervals, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ROOT / "data/analysis/article_condition_queries.jsonl")
    parser.add_argument("--trace", type=Path, default=ROOT / "data/analysis/article23_cards_dev.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data/analysis/article_rrf_cutoff_grid_dev.json")
    parser.add_argument("--aggregate", type=Path,
                        default=ROOT / "evals/reports/article_rrf_cutoff_grid_dev.json")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to((ROOT / "data/analysis").resolve()):
        parser.error("case-level output must stay under gitignored data/analysis/")
    rows, rankings = load_inputs(args.queries, args.trace)
    result = {
        "split": "dev", "cases": len(rows), "groups": len({row["case_group_id"] for row in rows}),
        "queries_sha256": hashlib.sha256(args.queries.read_bytes()).hexdigest(),
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "pool_sizes": POOL_SIZES, "rrf_ks": RRF_KS,
        "frozen": {"pool_size": FROZEN[0], "k": FROZEN[1], "weights": [1, 1]},
        "variants": {variant: evaluate_variant(rows, rankings, variant)
                     for variant in ("blind", "raw")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    public = {key: value for key, value in result.items() if key != "variants"}
    public["variants"] = {variant: {"grid": data["grid"],
                                    "intervals_vs_frozen": data["intervals_vs_frozen"]}
                          for variant, data in result["variants"].items()}
    args.aggregate.parent.mkdir(parents=True, exist_ok=True)
    args.aggregate.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    for variant in ("blind", "raw"):
        print(f"{variant} Hit@10, columns k={RRF_KS}")
        for n in POOL_SIZES:
            cells = result["variants"][variant]["grid"][str(n)]
            print(f"N={n:2} " + " ".join(str(cells[str(k)]["hit_count"]) for k in RRF_KS))
    print(f"Local case-level output: {args.out}")
    print(f"Aggregate-only output: {args.aggregate}")


if __name__ == "__main__":
    main()
