#!/usr/bin/env python3
"""Validate reviewed pair decisions and materialize a local MVP subset.

No gold norms, FAS decision text or outcomes are copied into the output.
Unresolved pairs remain ``hold`` rather than being treated as negatives.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def validate_candidate(candidate: dict, complaint_number: str, procurement_id: str) -> None:
    complaint_root = (ROOT / "data/raw/fas" / complaint_number).resolve(strict=True)
    notice_root = (ROOT / "data/raw/notices" / procurement_id).resolve(strict=True)
    for prefix, path_key, root in (
        ("claim", "complaint_path", complaint_root),
        ("document", "document_path", notice_root),
    ):
        path = Path(candidate[path_key]).resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(root):
            raise ValueError(f"source outside pair: {path}")
        content = path.read_text(encoding="utf-8")
        start = candidate[f"{prefix}_char_start"]
        end = candidate[f"{prefix}_char_end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(content):
            raise ValueError(f"invalid span: {path}")
        if content[start:end] != candidate[f"{prefix}_quote"]:
            raise ValueError(f"quote/offset mismatch: {path}")
        if prefix == "document" and hashlib.sha256(content.encode("utf-8")).hexdigest() != candidate["document_sha256"]:
            raise ValueError(f"source hash mismatch: {path}")


def materialize(rows: list[dict], decisions: dict, *, keep_pending: bool = False) -> list[dict]:
    include = decisions["reviewed_include"]
    exclude = decisions["reviewed_exclude"]
    hold = decisions.get("reviewed_hold", {})
    pair_include = decisions.get("reviewed_pair_include", {})
    pair_exclude = decisions.get("reviewed_pair_exclude", {})
    pair_hold = decisions.get("reviewed_pair_hold", {})
    groups = decisions.get("duplicate_groups", {})
    ids = {row["complaint_number"] for row in rows}
    decision_sets = [set(item) for item in
                     (include, exclude, hold, pair_include, pair_exclude, pair_hold)]
    if (len(rows) != len(ids) or
            sum(len(item) for item in decision_sets) != len(set().union(*decision_sets))):
        raise ValueError("duplicate or conflicting review decisions")
    if set().union(*decision_sets) - ids or set(groups) - (set(include) | set(pair_include)):
        raise ValueError("review decision references unknown or non-included pair")
    output = []
    for row in rows:
        number = row["complaint_number"]
        procurement = row["procurement_id"]
        result = {
            "complaint_number": number,
            "procurement_id": procurement,
            "case_group_id": groups.get(number, procurement),
            "split": "new_unassigned_pool",
            "annotation_level": "pair_review",
        }
        if number in include:
            index = include[number]
            if type(index) is not int or not 0 <= index < len(row["candidates"]):
                raise ValueError(f"invalid candidate index: {number}={index}")
            candidate = row["candidates"][index]
            validate_candidate(candidate, number, procurement)
            result.update(status="include", reason="published_condition_with_exact_locator",
                          annotation_level="pair_and_document_locator", condition=candidate)
        elif number in pair_include:
            complaint_root = (ROOT / "data/raw/fas" / number).resolve(strict=True)
            relative = pair_include[number]
            if not isinstance(relative, str) or not relative:
                raise ValueError(f"missing complaint source: {number}")
            meta = json.loads((complaint_root / "meta.json").read_text(encoding="utf-8"))
            if relative not in {item.get("text_path") for item in meta.get("extracted", [])}:
                raise ValueError(f"complaint source not extracted for pair: {number}")
            complaint_path = (complaint_root / relative).resolve(strict=True)
            if not complaint_path.is_file() or not complaint_path.is_relative_to(complaint_root):
                raise ValueError(f"complaint source outside pair: {number}")
            notice_root = (ROOT / "data/raw/notices" / procurement).resolve(strict=True)
            notice_meta = json.loads((notice_root / "meta.json").read_text(encoding="utf-8"))
            if not any(str(item.get("source", "")).startswith("files/") and
                       isinstance(item.get("text_path"), str) and
                       (notice_root / item["text_path"]).is_file()
                       for item in notice_meta.get("extracted", [])):
                raise ValueError(f"no extracted notice documents: {number}")
            result.update(
                status="include_pair_only",
                reason="published_44fz_notice_issue_semantically_reviewed",
                annotation_level="pair_only",
                complaint_path=str(complaint_path),
                locator_status="unverified",
            )
        elif number in exclude:
            result.update(status="exclude", reason=exclude[number])
        elif number in pair_exclude:
            result.update(status="exclude", reason=pair_exclude[number])
        elif number in hold:
            result.update(status="hold", reason=hold[number])
        elif number in pair_hold:
            result.update(status="hold", reason=pair_hold[number])
        elif row.get("status") == "hold":
            result.update(status="hold", reason=row.get("reason", "source_unavailable"))
        else:
            result.update(status="awaiting_review" if keep_pending else "hold", reason=(
                "candidate_needs_semantic_review" if row["candidates"]
                else "no_exact_condition_locator_found"
            ))
        output.append(result)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path,
                        default=ROOT / "data/analysis/condition_pair_review_candidates.jsonl")
    parser.add_argument("--decisions", type=Path,
                        default=ROOT / "data/analysis/condition_pair_review_decisions.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/condition_pair_subset_new.jsonl")
    parser.add_argument("--keep-pending", action="store_true",
                        help="Keep unreviewed rows explicit instead of treating them as hold")
    args = parser.parse_args()
    candidates = [json.loads(line) for line in args.candidates.read_text(encoding="utf-8").splitlines()]
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    rows = materialize(candidates, decisions, keep_pending=args.keep_pending)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print("pairs:", len(rows), "status:", dict(Counter(row["status"] for row in rows)),
          "unique_included_notices:", len({row["procurement_id"] for row in rows
                                          if row["status"] == "include"}))
    print(args.output)


if __name__ == "__main__":
    main()
