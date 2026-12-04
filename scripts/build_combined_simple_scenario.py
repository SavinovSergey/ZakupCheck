#!/usr/bin/env python3
"""Combine runnable new positives with the previously reviewed document subset.

The old dev/eval assignments are preserved. Additional holdout groups are
selected from new dev without looking at labels. Detailed output stays local.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from scripts.build_simple_article_dataset import canonical_fragment
else:
    from build_simple_article_dataset import canonical_fragment

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
NOTICES = ROOT / "data/raw/notices"
SPLIT_VERSION = "combined-simple-scenario-v1"
NORM_ID = re.compile(r"^44FZ:([^:]+):art\.([\d.]+)(?::ch\.([\d.]+))?(?::p\.([\d.]+))?$")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def promoted_groups(rows: list[dict], target_cases: int) -> list[str]:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] == "dev":
            by_group[row["case_group_id"]].append(row)
    ranked = sorted(by_group, key=lambda group: (
        hashlib.sha256(f"{SPLIT_VERSION}\0{group}".encode()).hexdigest(), group
    ))
    selected = []
    remaining = target_cases
    for group in ranked:
        size = len(by_group[group])
        if size <= remaining:
            selected.append(group)
            remaining -= size
        if remaining == 0:
            break
    if remaining:
        raise ValueError(f"cannot select {target_cases} whole-group cases; {remaining} missing")
    return selected


def validate_new_gold(row: dict, norm_ids: set[str]) -> None:
    gold_norms = row["target"]["gold_norms"]
    resolutions = row["corpus_audit"]["gold_norm_resolution"]
    if (not gold_norms or len(resolutions) != len(gold_norms)
            or any(result["status"] != "found" or result["norm_id"] not in norm_ids
                   for result in resolutions)):
        raise ValueError(f"new case lacks addressable gold norm: {row['case_id']}")


def old_case_row(item: dict, cases_dir: Path, notices_root: Path, norm_ids: set[str]) -> dict:
    case = json.loads((cases_dir / f"{item['case_id']}.json").read_text(encoding="utf-8"))
    if (item["status"] != "include" or case["annotation_status"] != "verified"
            or case["outcome"] != "upheld" or case["split"] != item["split"]
            or case["case_group_id"] != item["case_group_id"]
            or case["procurement_id"] != item["procurement_id"]
            or case["edition_id"] != item["edition_id"]):
        raise ValueError(f"old case/subset mismatch: {item['case_id']}")
    if not case.get("complaint_argument_blind") or not case.get("gold_norms"):
        raise ValueError(f"old case lacks blind argument or gold: {item['case_id']}")
    if date.fromisoformat(case["notice_date"]) < date.fromisoformat(case["edition_id"]):
        raise ValueError(f"old notice precedes selected edition: {item['case_id']}")
    if not set(case["gold_norms"]).issubset(norm_ids):
        raise ValueError(f"old gold norm absent from corpus: {item['case_id']}")
    norms = []
    for value in case["gold_norms"]:
        match = NORM_ID.fullmatch(value)
        if not match or match.group(1) != case["edition_id"]:
            raise ValueError(f"invalid old gold norm: {value}")
        norms.append({"law": "44-ФЗ", "article": match.group(2),
                      "part": match.group(3), "point": match.group(4), "norm_id": value})
    fragments = []
    for index, fragment in enumerate(item["fragments"], 1):
        original = Path(fragment["path"])
        if not original.is_absolute():
            original = ROOT / original
        fragments.append(canonical_fragment(
            {**fragment, "path": str(original)}, notices_root,
            f"fragment_{index}", fragment["role"],
        ))
    if len({fragment["fragment_id"] for fragment in fragments}) != len(fragments):
        raise ValueError(f"duplicate old fragment IDs: {item['case_id']}")
    claims = [fragment for fragment in fragments if fragment["role"] == "claim"]
    if not claims or max(len(fragment["quote"].strip()) for fragment in claims) < 20:
        raise ValueError(f"old case lacks quoteable claim: {item['case_id']}")
    request = {
        "complaint_argument": case["complaint_argument_blind"],
        "edition_id": case["edition_id"],
        "fragments": [{key: fragment[key] for key in
                       ("fragment_id", "path", "role", "char_start", "char_end")}
                      for fragment in fragments],
    }
    return {
        "case_id": item["case_id"],
        "case_group_id": item["case_group_id"],
        "procurement_id": item["procurement_id"],
        "source_cohort": "original_verified",
        "split": "dev" if item["split"] == "dev" else "holdout",
        "pipeline_request": request,
        "target": {
            "gold_articles": sorted({norm["article"] for norm in norms}, key=lambda x: (int(x.split('.')[0]), x)),
            "gold_norms": norms,
        },
        "provenance": {"old_split": item["split"], "old_case_path": str(cases_dir / f"{item['case_id']}.json")},
    }


def combine(new_rows: list[dict], old_rows: list[dict], *, holdout_target: int,
            cases_dir: Path, notices_root: Path, norm_ids: set[str]) -> tuple[list[dict], list[str]]:
    new = [row for row in new_rows if row.get("pipeline_request") is not None]
    old = [old_case_row(row, cases_dir, notices_root, norm_ids)
           for row in old_rows if row["status"] == "include"]
    if len(new) != 160 or Counter(row["split"] for row in new) != {"dev": 133, "holdout": 27}:
        raise ValueError("new runnable cohort changed; review split before combining")
    if len(old) != 29 or Counter(row["split"] for row in old) != {"dev": 22, "holdout": 7}:
        raise ValueError("old included cohort changed; review split before combining")
    if {row["case_id"] for row in new} & {row["case_id"] for row in old}:
        raise ValueError("duplicate case across cohorts")
    if {row["procurement_id"] for row in new} & {row["procurement_id"] for row in old}:
        raise ValueError("duplicate procurement across cohorts")
    required = holdout_target - sum(row["split"] == "holdout" for row in new + old)
    if required < 0:
        raise ValueError("holdout target below preserved holdout count")
    promoted = promoted_groups(new, required) if required else []
    promoted_set = set(promoted)
    combined = []
    for row in new:
        validate_new_gold(row, norm_ids)
        copy = {**row, "source_cohort": "new_positive"}
        if copy["case_group_id"] in promoted_set:
            copy["split"] = "holdout"
        combined.append(copy)
    combined.extend(old)
    groups: dict[str, str] = {}
    procurements: dict[str, str] = {}
    for row in combined:
        group, split = row["case_group_id"], row["split"]
        if group in groups and groups[group] != split:
            raise ValueError(f"group crosses split: {group}")
        groups[group] = split
        procurement = row["procurement_id"]
        if procurement in procurements and procurements[procurement] != split:
            raise ValueError(f"procurement crosses split: {procurement}")
        procurements[procurement] = split
    if sum(row["split"] == "holdout" for row in combined) != holdout_target:
        raise ValueError("holdout target not met")
    return sorted(combined, key=lambda row: (row["source_cohort"], row["case_id"])), promoted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, default=ANALYSIS / "simple_article_positive.jsonl")
    parser.add_argument("--old-subset", type=Path, default=ANALYSIS / "document_condition_subset.jsonl")
    parser.add_argument("--cases-dir", type=Path, default=ROOT / "evals/cases")
    parser.add_argument("--notices-root", type=Path, default=NOTICES)
    parser.add_argument("--edition-dir", type=Path, default=ROOT / "data/law/2026-08-04")
    parser.add_argument("--output", type=Path, default=ANALYSIS / "simple_scenario_combined.jsonl")
    parser.add_argument("--manifest", type=Path, default=ANALYSIS / "simple_scenario_combined_manifest.json")
    parser.add_argument("--requests-dir", type=Path, default=ANALYSIS)
    parser.add_argument("--holdout", type=int, default=50)
    parser.add_argument("--accept-new-source", action="store_true",
                        help="Explicitly replace a frozen split after source data changes")
    args = parser.parse_args()
    norm_ids = {json.loads(line)["norm_id"] for line in
                (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines()}
    combined, promoted = combine(read_jsonl(args.new), read_jsonl(args.old_subset),
                                 holdout_target=args.holdout, cases_dir=args.cases_dir,
                                 notices_root=args.notices_root, norm_ids=norm_ids)
    groups = {row["case_group_id"]: row["split"] for row in combined}
    manifest = {
        "schema_version": 1, "split_version": SPLIT_VERSION,
        "split_rule": "preserve original dev/eval and new holdout; promote whole new dev groups by SHA-256 without labels",
        "source_sha256": {"new": source_hash(args.new), "old_subset": source_hash(args.old_subset)},
        "cases": len(combined), "groups": len(groups),
        "split_cases": dict(sorted(Counter(row["split"] for row in combined).items())),
        "split_groups": dict(sorted(Counter(groups.values()).items())),
        "cohorts": dict(sorted(Counter(
            f"{row['source_cohort']}:{row['split']}" for row in combined
        ).items())),
        "promoted_new_dev_groups": promoted,
    }
    if args.manifest.exists() and not args.accept_new_source:
        previous = json.loads(args.manifest.read_text(encoding="utf-8"))
        if (previous.get("source_sha256") != manifest["source_sha256"]
                or previous.get("promoted_new_dev_groups") != promoted
                or previous.get("split_cases") != manifest["split_cases"]):
            raise ValueError("frozen combined split changed; review and pass --accept-new-source")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.requests_dir.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in combined), encoding="utf-8")
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split in ("dev", "holdout"):
        requests = ({"case_id": row["case_id"], "request": row["pipeline_request"]}
                    for row in combined if row["split"] == split)
        (args.requests_dir / f"simple_scenario_requests_{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests), encoding="utf-8"
        )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
