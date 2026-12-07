#!/usr/bin/env python3
"""Join the audited dev gold with the current cases and article queries.

Keep the historical v2 files intact: their rankings and reports are tied to
older input hashes. Holdout rows are checked for presence but never written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import build_argument_gold_dev_v2 as gold

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
CASES_SHA256 = "c1fa616fd6cb144ae1a86f64477aa6c8369c3f03e7d80c9d34fb3ffa39c8e50a"
QUERIES_SHA256 = "4c7014674c6659faf75bf72c7d61017803418c40da432b1b672acbcb2bd59c6e"
UNITS_SHA256 = gold.FROZEN_UNITS_SHA256


def build(cases: list[dict], queries: list[dict], annotations: list[dict],
          units: set[str], historical: list[dict]) -> tuple[list[dict], list[dict], dict]:
    current, audit_meta = gold.build(cases, annotations, units)
    old = {row["case_id"]: row for row in historical}
    if set(old) != {row["case_id"] for row in current}:
        raise ValueError("audited dev case IDs changed")
    if any(row["target"] != old[row["case_id"]]["target"] for row in current):
        raise ValueError("gold target changed since historical v2")
    base_by_id = {row["case_id"]: row for row in cases}
    query_by_id = {row["case_id"]: row for row in queries}
    if (len(query_by_id) != len(queries) or len(base_by_id) != len(cases)
            or set(query_by_id) != set(base_by_id)
            or len(cases) != 189 or len(queries) != 189
            or sum(row["split"] == "holdout" for row in queries) != 50):
        raise ValueError("current cases and queries are not a complete 189-case pair")
    selected = []
    for case in current:
        query = query_by_id[case["case_id"]]
        base = base_by_id[case["case_id"]]
        if (case["split"] != query["split"] or case["case_group_id"] != query["case_group_id"]
                or base["target"]["gold_articles"] != query["gold_articles"]
                or not query["blind_query"] or not query["raw_query"]):
            raise ValueError(f"query/case mismatch: {case['case_id']}")
        aligned = dict(query)
        aligned["gold_articles"] = case["target"]["gold_articles"]
        selected.append(aligned)
    changed_inputs = [row["case_id"] for row in current
                      if row.get("input") != old[row["case_id"]].get("input")]
    changed_requests = [row["case_id"] for row in current
                        if row.get("pipeline_request") != old[row["case_id"]].get("pipeline_request")]
    meta = {
        "version": "claim_specific_dev_current_v3",
        "cases": len(current), "labels": audit_meta["labels"],
        "corrected_cases": audit_meta["changed_cases"],
        "excluded_ids": audit_meta["excluded_ids"],
        "changed_input_ids_since_v2": changed_inputs,
        "changed_request_ids_since_v2": changed_requests,
        "holdout_written": 0,
    }
    return current, selected, meta


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=gold.CASES)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--units", type=Path, default=gold.UNITS)
    parser.add_argument("--audit", type=Path, default=gold.AUDIT)
    parser.add_argument("--historical", type=Path, default=gold.OUT)
    parser.add_argument("--out-cases", type=Path, default=ANALYSIS / "simple_scenario_dev_gold_current_v3.jsonl")
    parser.add_argument("--out-queries", type=Path, default=ANALYSIS / "article_condition_queries_dev_gold_current_v3.jsonl")
    parser.add_argument("--out-meta", type=Path, default=ANALYSIS / "exact_norm_inputs_current_v3.meta.json")
    args = parser.parse_args()
    expected = ((args.cases, CASES_SHA256), (args.queries, QUERIES_SHA256),
                (args.units, UNITS_SHA256))
    for path, digest in expected:
        if gold.sha256(path) != digest:
            raise ValueError(f"frozen input changed: {path}")
    if any(not path.resolve().is_relative_to(ANALYSIS.resolve())
           for path in (args.out_cases, args.out_queries, args.out_meta)):
        raise ValueError("outputs must stay in data/analysis")
    units = {row["norm_id"] for row in gold.read_jsonl(args.units) if not row.get("is_repealed")}
    cases, queries, meta = build(gold.read_jsonl(args.cases), gold.read_jsonl(args.queries),
                                 gold.read_jsonl(args.audit), units, gold.read_jsonl(args.historical))
    write_jsonl(args.out_cases, cases)
    write_jsonl(args.out_queries, queries)
    meta["source_sha256"] = {
        "cases": gold.sha256(args.cases), "queries": gold.sha256(args.queries),
        "units": gold.sha256(args.units), "audit": gold.sha256(args.audit),
        "historical_gold_v2": gold.sha256(args.historical),
    }
    meta["output_sha256"] = {"cases": gold.sha256(args.out_cases),
                             "queries": gold.sha256(args.out_queries)}
    args.out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} dev cases and {len(queries)} aligned queries; "
          f"{len(meta['changed_input_ids_since_v2'])} case inputs updated")


if __name__ == "__main__":
    main()
