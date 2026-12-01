#!/usr/bin/env python3
"""Replay the frozen article-search dev metrics without models or case texts.

Use --export-local only on the research machine. It exports gold article IDs and
top-10 article rankings, never complaint text, document fragments or holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT = ROOT / "evals/snapshots/article_rrf_dev.json"
STAGE = "verbatim_facet_dense"
METHODS = ("summary.dense", "bm25", "rrf_summary_dense_bm25")
CUTOFFS = (3, 5, 10)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(gold: list[str], ranking: list[str], cutoff: int) -> tuple[float, float, float, float]:
    gold_set = {f"art.{value}" if not value.startswith("art.") else value for value in gold}
    if not gold_set or len(ranking) != len(set(ranking)) or cutoff < 1:
        raise ValueError("invalid gold, ranking or cutoff")
    found = gold_set.intersection(ranking[:cutoff])
    dcg = sum(1 / math.log2(position + 2) for position, article in enumerate(ranking[:cutoff])
              if article in gold_set)
    idcg = sum(1 / math.log2(position + 2) for position in range(min(cutoff, len(gold_set))))
    return float(bool(found)), len(found) / len(gold_set), dcg / idcg, float(found == gold_set)


def summarize(snapshot: dict) -> dict:
    if snapshot.get("schema_version") != 1 or snapshot.get("split") != "dev":
        raise ValueError("expected dev snapshot v1")
    if set(snapshot) != {"schema_version", "split", "stage", "description", "provenance", "cases", "expected"}:
        raise ValueError("unexpected snapshot fields")
    rows = snapshot.get("cases")
    if not isinstance(rows, list) or len(rows) != 139:
        raise ValueError("expected exactly 139 dev cases")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate case IDs")
    if any(not row.get("group") for row in rows):
        raise ValueError("missing case group")
    if any(set(row) != {"id", "group", "gold", "blind", "raw"} for row in rows):
        raise ValueError("unexpected case fields")
    result: dict = {"cases": len(rows), "groups": len({row["group"] for row in rows}), "variants": {}}
    for variant in ("blind", "raw"):
        result["variants"][variant] = {}
        for method in METHODS:
            result["variants"][variant][method] = {}
            for cutoff in CUTOFFS:
                values = []
                for row in rows:
                    rankings = row[variant]
                    if set(rankings) != set(METHODS):
                        raise ValueError("missing or extra ranking method")
                    ranking = rankings[method]
                    if len(ranking) != 10 or any(not article.startswith("art.") for article in ranking):
                        raise ValueError("rankings must contain 10 article IDs")
                    values.append(metrics(row["gold"], ranking, cutoff))
                result["variants"][variant][method][str(cutoff)] = {
                    "hit_count": int(sum(value[0] for value in values)),
                    "recall": sum(value[1] for value in values) / len(values),
                    "ndcg": sum(value[2] for value in values) / len(values),
                    "all_hit_count": int(sum(value[3] for value in values)),
                }
    return result


def matches_expected_summary(result: dict, expected: dict) -> bool:
    """Compare a frozen summary across Python versions without hiding metric drift."""
    if not isinstance(expected, dict) or result.keys() != expected.keys():
        return False
    if result["cases"] != expected["cases"] or result["groups"] != expected["groups"]:
        return False
    if result["variants"].keys() != expected["variants"].keys():
        return False
    for variant, methods in result["variants"].items():
        expected_methods = expected["variants"][variant]
        if methods.keys() != expected_methods.keys():
            return False
        for method, cutoffs in methods.items():
            expected_cutoffs = expected_methods[method]
            if cutoffs.keys() != expected_cutoffs.keys():
                return False
            for cutoff, values in cutoffs.items():
                frozen = expected_cutoffs[cutoff]
                if values.keys() != frozen.keys():
                    return False
                for name, value in values.items():
                    if name in {"recall", "ndcg"}:
                        if not math.isclose(value, frozen[name], rel_tol=0, abs_tol=1e-12):
                            return False
                    elif value != frozen[name]:
                        return False
    return True


def export_local(queries: Path, trace_path: Path) -> dict:
    source_rows = sorted((row for row in read_jsonl(queries) if row["split"] == "dev"),
                         key=lambda row: row["case_id"])
    if len(source_rows) != 139 or len({row["case_id"] for row in source_rows}) != 139:
        raise ValueError("expected 139 unique dev rows")
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    if len(trace["rankings"]) != 278 or trace["fingerprint"]["model"] != "Roflmax/bge-m3-russian-legal":
        raise ValueError("unexpected source trace")
    groups = {value: f"group_{index:03d}" for index, value in enumerate(
        sorted({row["case_group_id"] for row in source_rows}), 1)}
    cases = []
    for index, row in enumerate(source_rows, 1):
        case = {"id": f"dev_{index:03d}", "group": groups[row["case_group_id"]],
                "gold": sorted(set(row["gold_articles"]))}
        for variant in ("blind", "raw"):
            key = f"{row['case_id']}:{variant}"
            case[variant] = {method: trace["rankings"][key][STAGE][method][:10] for method in METHODS}
        cases.append(case)
    snapshot = {
        "schema_version": 1, "split": "dev", "stage": STAGE,
        "description": "Text-free metric replay; not a rerun of retrieval or an independent holdout result.",
        "provenance": {
            "queries_sha256": hashlib.sha256(queries.read_bytes()).hexdigest(),
            "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
            "corpus_sha256": trace["fingerprint"]["base"]["corpus_sha256"],
            "query_version": trace["fingerprint"]["base"]["query_version"],
            "dense_model": trace["fingerprint"]["model"],
            "summary_card_sha256": trace["fingerprint"]["cards"]["verbatim_facet"],
            "rrf_k": 30, "rrf_weights": [1, 1],
        },
        "cases": cases,
        "expected": {},
    }
    snapshot["expected"] = summarize(snapshot)
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--export-local", action="store_true", help="Export text-free dev snapshot from local research traces")
    parser.add_argument("--queries", type=Path, default=ROOT / "data/analysis/article_condition_queries.jsonl")
    parser.add_argument("--trace", type=Path, default=ROOT / "data/analysis/article23_cards_dev.json")
    args = parser.parse_args()
    if args.export_local:
        snapshot = export_local(args.queries, args.trace)
        serialized = json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
        if args.snapshot.exists() and args.snapshot.read_text(encoding="utf-8") != serialized:
            raise ValueError("existing frozen snapshot differs; will not overwrite")
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(serialized, encoding="utf-8")
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    result = summarize(snapshot)
    if not matches_expected_summary(result, snapshot["expected"]):
        raise ValueError("snapshot metrics do not match expected values")
    print(f"{result['cases']} dev cases, {result['groups']} groups; stage={snapshot['stage']}")
    for variant in ("blind", "raw"):
        for method in METHODS:
            values = result["variants"][variant][method]["10"]
            print(f"{variant:5} {method:24} Hit@10 {values['hit_count']}/139  "
                  f"Recall@10 {values['recall']:.3f}  NDCG@10 {values['ndcg']:.3f}  "
                  f"all-hit {values['all_hit_count']}/139")


if __name__ == "__main__":
    main()
