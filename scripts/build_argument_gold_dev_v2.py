#!/usr/bin/env python3
"""Apply claim-specific, source-checked corrections to the frozen dev gold.

The original combined dataset stays unchanged. Detailed case IDs and decision
excerpts remain in gitignored data/analysis/. Holdout is never read into the
output and cannot be changed by this overlay.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
CASES = ANALYSIS / "simple_scenario_combined.jsonl"
UNITS = ROOT / "data/law/2026-08-04/norm_units.jsonl"
AUDIT = ANALYSIS / "argument_gold_dev_v2.jsonl"
OUT = ANALYSIS / "simple_scenario_dev_gold_v2.jsonl"
META = ANALYSIS / "simple_scenario_dev_gold_v2.meta.json"
FROZEN_CASES_SHA256 = "b6fc665e3f41f0b0a24fd42413fc8b7b29e59eb52588acbf657478d5cf1f3d75"
FROZEN_UNITS_SHA256 = "a24917d32161cd35bbc3c25a36c3b164e0cd09c732f976454cdb6ac6969ee527"
NORM_ID = re.compile(r"^44FZ:2026-08-04:art\.([\d.]+)(?::ch\.([\d.]+))?(?::p\.([\d.]+))?$")
EXCLUDE_STATUSES = {"exclude_rejected_argument", "exclude_no_claim_specific_finding"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm_ids(case: dict) -> list[str]:
    if case["source_cohort"] == "original_verified":
        return [norm["norm_id"] for norm in case["target"]["gold_norms"]]
    return [row["norm_id"] for row in case["corpus_audit"]["gold_norm_resolution"]]


def decision_path(case: dict) -> Path:
    if case["source_cohort"] == "new_positive":
        return Path(case["provenance"]["decision_path"]).resolve()
    old_case = json.loads(Path(case["provenance"]["old_case_path"]).read_text(encoding="utf-8"))
    paths = {str((ROOT / evidence["decision_span"]["path"]).resolve())
             for evidence in old_case["gold_evidence"]}
    if len(paths) != 1:
        raise ValueError(f"ambiguous decision paths: {case['case_id']}")
    return Path(paths.pop())


def validate_annotation(case: dict, annotation: dict, units: set[str]) -> None:
    case_id = case["case_id"]
    if case["split"] != "dev" or annotation["old_gold_norm_ids"] != norm_ids(case):
        raise ValueError(f"audit does not match frozen dev gold: {case_id}")
    source = (ROOT / annotation["decision_path"]).resolve()
    if source != decision_path(case) or not source.is_relative_to(ROOT / "data/raw/fas"):
        raise ValueError(f"decision path mismatch: {case_id}")
    if sha256(source) != annotation["decision_sha256"]:
        raise ValueError(f"decision changed since gold audit: {case_id}")
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    ranges = annotation["evidence_line_ranges"]
    if not ranges or any(len(pair) != 2 or not (1 <= pair[0] <= pair[1] <= len(lines)) for pair in ranges):
        raise ValueError(f"invalid decision evidence lines: {case_id}")
    excerpts = ["".join(lines[start - 1:end]) for start, end in ranges]
    if excerpts != annotation["decision_excerpts"]:
        raise ValueError(f"decision evidence changed: {case_id}")
    new = annotation["new_gold_norm_ids"]
    if len(new) != len(set(new)) or any(norm_id not in units for norm_id in new):
        raise ValueError(f"invalid corrected gold: {case_id}")
    if annotation["status"] in EXCLUDE_STATUSES:
        if new:
            raise ValueError(f"excluded argument has positive gold: {case_id}")
    elif annotation["status"] == "corrected":
        if not new or new == annotation["old_gold_norm_ids"]:
            raise ValueError(f"no gold correction: {case_id}")
    else:
        raise ValueError(f"unknown audit status: {case_id}")


def corrected_case(case: dict, annotation: dict) -> dict:
    result = json.loads(json.dumps(case, ensure_ascii=False))
    labels = []
    resolutions = []
    for norm_id in annotation["new_gold_norm_ids"]:
        match = NORM_ID.fullmatch(norm_id)
        if match is None:
            raise ValueError(f"incorrect edition or locator: {norm_id}")
        article, part, point = match.groups()
        label = {"law": "44-ФЗ", "article": article, "part": part, "point": point}
        if result["source_cohort"] == "original_verified":
            label["norm_id"] = norm_id
        labels.append(label)
        resolutions.append({"gold_norm": {key: label[key] for key in ("law", "article", "part", "point")},
                            "norm_id": norm_id, "status": "found"})
    result["target"]["gold_norms"] = labels
    result["target"]["gold_articles"] = sorted({row["article"] for row in labels},
                                                  key=lambda value: (int(value.split(".")[0]), value))
    if result["source_cohort"] == "new_positive":
        result["corpus_audit"]["gold_norm_resolution"] = resolutions
        result["corpus_audit"]["gold_articles_found"] = True
    result["gold_audit_version"] = "claim_specific_dev_v2"
    return result


def build(cases: list[dict], annotations: list[dict], units: set[str]) -> tuple[list[dict], dict]:
    by_id = {row["case_id"]: row for row in cases}
    if len(by_id) != len(cases):
        raise ValueError("duplicate cases in frozen combined dataset")
    by_annotation = {row["case_id"]: row for row in annotations}
    if len(by_annotation) != len(annotations) or not set(by_annotation) <= set(by_id):
        raise ValueError("duplicate or unknown gold audit case ID")
    for case_id, annotation in by_annotation.items():
        validate_annotation(by_id[case_id], annotation, units)
    output = []
    for case in cases:
        if case["split"] != "dev":
            continue
        annotation = by_annotation.get(case["case_id"])
        if annotation is None:
            output.append(case)
        elif annotation["status"] == "corrected":
            output.append(corrected_case(case, annotation))
    if len(output) != sum(row["split"] == "dev" for row in cases) - sum(
            row["status"] in EXCLUDE_STATUSES for row in annotations):
        raise ValueError("unexpected audited dev size")
    meta = {
        "version": "claim_specific_dev_v2",
        "cases": len(output),
        "changed_cases": sum(row["status"] == "corrected" for row in annotations),
        "excluded_cases": sum(row["status"] in EXCLUDE_STATUSES for row in annotations),
        "excluded_reasons": dict(Counter(row["status"] for row in annotations
                                         if row["status"] in EXCLUDE_STATUSES)),
        "labels": sum(len(norm_ids(row)) for row in output),
        "cohorts": dict(Counter(row["source_cohort"] for row in output)),
        "excluded_ids": sorted(row["case_id"] for row in annotations
                               if row["status"] in EXCLUDE_STATUSES),
    }
    return output, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--units", type=Path, default=UNITS)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--meta", type=Path, default=META)
    args = parser.parse_args()
    if sha256(args.cases) != FROZEN_CASES_SHA256 or sha256(args.units) != FROZEN_UNITS_SHA256:
        raise ValueError("frozen combined dataset or law corpus changed")
    if not all(path.resolve().is_relative_to(ANALYSIS.resolve()) for path in (args.audit, args.out, args.meta)):
        raise ValueError("detailed audit and corrected dev dataset must stay in data/analysis")
    units = {row["norm_id"] for row in read_jsonl(args.units) if not row.get("is_repealed")}
    output, meta = build(read_jsonl(args.cases), read_jsonl(args.audit), units)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8")
    meta["input_sha256"] = {"combined_cases": sha256(args.cases), "norm_units": sha256(args.units),
                            "argument_gold_audit": sha256(args.audit)}
    meta["output_sha256"] = sha256(args.out)
    args.meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {meta['cases']} dev cases, {meta['changed_cases']} corrected, "
          f"{meta['excluded_cases']} excluded")


if __name__ == "__main__":
    main()
