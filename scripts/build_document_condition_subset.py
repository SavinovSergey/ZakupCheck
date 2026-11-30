#!/usr/bin/env python3
"""Materialize a *separate* document-condition subset without changing the benchmark.

The manually reviewed case decisions and source selectors live in gitignored
data/analysis/. Gold norms, outcomes and FAS conclusions are never copied into
the resulting manifest. The eval split is audited, not used for tuning.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _unique_position(text: str, needle: str, occurrence: int | None) -> int:
    if not needle:
        raise ValueError("empty selector")
    count = text.count(needle)
    if count == 0 or (count != 1 and occurrence is None):
        raise ValueError(f"missing or ambiguous selector {needle!r}: {count} matches")
    if occurrence is not None and (type(occurrence) is not int or not 0 <= occurrence < count):
        raise ValueError(f"invalid occurrence {occurrence!r} for {needle!r}")
    at = 0
    for _ in range((occurrence or 0) + 1):
        found = text.find(needle, at)
        at = found + len(needle)
    return found


def resolve_fragment(spec: dict, documents_root: Path, procurement_id: str) -> dict:
    relative = Path(spec["path"])
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:2] != (procurement_id, "text"):
        raise ValueError(f"source is not inside procurement {procurement_id}: {relative}")
    root = documents_root.resolve(strict=True)
    source = (root / relative).resolve(strict=True)
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError(f"invalid source: {relative}")
    content = source.read_text(encoding="utf-8")
    if "anchor" in spec:
        anchor = spec["anchor"]
        start = _unique_position(content, anchor, spec.get("occurrence"))
        end = start + len(anchor)
        before, after = spec.get("before", 0), spec.get("after", 0)
        if type(before) is not int or type(after) is not int or min(before, after) < 0:
            raise ValueError("before/after must be nonnegative integers")
        start, end = max(0, start - before), min(len(content), end + after)
        if spec.get("whole_lines", True):
            start = content.rfind("\n", 0, start) + 1
            line_end = content.find("\n", end)
            end = len(content) if line_end < 0 else line_end
    else:
        first, last = spec["start"], spec["end"]
        start = _unique_position(content, first, spec.get("occurrence"))
        last_at = content.find(last, start + len(first))
        if last_at < 0:
            raise ValueError(f"missing end selector {last!r}")
        end = last_at + len(last)
    if not 0 <= start < end <= len(content) or not content[start:end].strip():
        raise ValueError(f"invalid or empty span: {relative}")
    return {
        "fragment_id": spec["fragment_id"],
        "role": spec["role"],
        "path": str(Path("data/raw/notices") / relative),
        "char_start": start,
        "char_end": end,
        "quote": content[start:end],
        "source_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


def _decisions(review: dict) -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    for status, reason, ids in [
        ("include", "published_condition_with_locator", review["include"]),
        *[("hold", reason, ids) for reason, ids in review["hold"].items()],
        *[("exclude", reason, ids) for reason, ids in review["exclude"].items()],
    ]:
        for case_id in ids:
            if case_id in result:
                raise ValueError(f"duplicate review decision: {case_id}")
            result[case_id] = status, reason
    return result


def build_rows(cases_dir: Path, documents_root: Path, review: dict,
               locator_manifests: list[list[dict]]) -> list[dict]:
    decisions = _decisions(review)
    selectors: dict[str, dict] = {}
    for manifest in locator_manifests:
        for entry in manifest:
            case_id = entry["case_id"]
            if case_id in selectors:
                raise ValueError(f"duplicate locator: {case_id}")
            selectors[case_id] = entry
    rows = []
    for path in sorted(cases_dir.glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        if case.get("annotation_status") != "verified":
            continue
        case_id = case["case_id"]
        if case_id not in decisions:
            raise ValueError(f"verified case has no review decision: {case_id}")
        status, reason = decisions[case_id]
        row = {
            "case_id": case_id,
            "case_group_id": case["case_group_id"],
            "split": case["split"],
            "edition_id": case["edition_id"],
            "procurement_id": case["procurement_id"],
            "status": status,
            "reason": reason,
        }
        if case_id in review.get("notes", {}):
            row["review_note"] = review["notes"][case_id]
        if status == "include":
            if case_id not in selectors:
                raise ValueError(f"included case has no locator: {case_id}")
            fragments = [resolve_fragment(spec, documents_root, case["procurement_id"])
                         for spec in selectors[case_id]["fragments"]]
            if not any(item["role"] == "claim" for item in fragments):
                raise ValueError(f"included case has no claim: {case_id}")
            if len({item["fragment_id"] for item in fragments}) != len(fragments):
                raise ValueError(f"duplicate fragment ids: {case_id}")
            row["fragments"] = fragments
        elif case_id in selectors:
            raise ValueError(f"locator assigned to non-included case: {case_id}")
        rows.append(row)
    seen = {row["case_id"] for row in rows}
    if seen != set(decisions) or set(selectors) != set(review["include"]):
        raise ValueError(f"review/selector mismatch: missing={set(decisions) - seen}, "
                         f"extra={seen - set(decisions)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-dir", type=Path, default=ROOT / "evals/cases")
    parser.add_argument("--documents-root", type=Path, default=ROOT / "data/raw/notices")
    parser.add_argument("--review", type=Path,
                        default=ROOT / "data/analysis/document_condition_scope_review.json")
    parser.add_argument("--locator-manifest", type=Path, action="append", default=None)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/document_condition_subset.jsonl")
    args = parser.parse_args()
    manifest_paths = args.locator_manifest or [
        ROOT / "data/analysis/generation_10_dev_manifest.json",
        ROOT / "data/analysis/document_condition_extra_locators.json",
    ]
    review = json.loads(args.review.read_text(encoding="utf-8"))
    locators = [json.loads(path.read_text(encoding="utf-8")) for path in manifest_paths]
    rows = build_rows(args.cases_dir, args.documents_root, review, locators)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8")
    counts = Counter((row["split"], row["status"]) for row in rows)
    print("verified:", len(rows), "counts:", dict(sorted(counts.items())))
    print(args.output)


if __name__ == "__main__":
    main()
