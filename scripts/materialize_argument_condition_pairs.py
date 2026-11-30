#!/usr/bin/env python3
"""Materialize reviewed one-argument/one-condition inputs from the new local pool.

The review file and output stay in gitignored data/analysis/. A lexical match is
not promoted to a verified pair without an explicit argument review entry.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

if __package__:
    from scripts.materialize_condition_pair_review import ROOT, validate_candidate
    from scripts.prepare_condition_pair_review import source_entries
else:
    from materialize_condition_pair_review import ROOT, validate_candidate
    from prepare_condition_pair_review import source_entries


def materialize(rows: list[dict], review: dict[str, dict]) -> list[dict]:
    ids = {row["complaint_number"] for row in rows}
    if len(ids) != len(rows) or set(review) - ids:
        raise ValueError("duplicate pair or review entry for unknown pair")
    output: list[dict] = []
    for row in rows:
        number = row["complaint_number"]
        entry = review.get(number)
        result = {key: row[key] for key in (
            "complaint_number", "procurement_id", "case_group_id", "split"
        )}
        if row["status"] in {"exclude", "hold", "awaiting_review"}:
            if entry is not None:
                raise ValueError(f"review entry for excluded/held/pending pair: {number}")
            result.update(status=row["status"], reason=row["reason"])
        elif entry is None:
            result.update(status="awaiting_document_locator" if row["status"] == "include_pair_only"
                          else "awaiting_argument_review")
        elif entry["status"] in {"hold", "exclude"}:
            if not isinstance(entry.get("reason"), str) or not entry["reason"]:
                raise ValueError(f"missing hold reason: {number}")
            result.update(status=entry["status"], reason=entry["reason"])
        elif entry["status"] == "ready":
            argument = entry.get("complaint_argument")
            if not isinstance(argument, str) or not argument.strip():
                raise ValueError(f"missing complaint argument: {number}")
            if row["status"] == "include":
                condition = row["condition"]
                validate_candidate(condition, number, row["procurement_id"])
                complaint_path = Path(condition["complaint_path"])
                start, end = condition["claim_char_start"], condition["claim_char_end"]
                document_path = Path(condition["document_path"])
                document_start, document_end = condition["document_char_start"], condition["document_char_end"]
                document_hash = condition["document_sha256"]
            elif row["status"] == "include_pair_only":
                selector = entry.get("document_selector")
                if not isinstance(selector, dict):
                    raise ValueError(f"ready pair has no verified document locator: {number}")
                complaint_path = Path(row["complaint_path"]).resolve(strict=True)
                complaint_root = (ROOT / "data/raw/fas" / number).resolve(strict=True)
                if not complaint_path.is_relative_to(complaint_root):
                    raise ValueError(f"complaint source outside pair: {number}")
                source = complaint_path.read_text(encoding="utf-8")
                anchor = entry.get("argument_anchor")
                if not isinstance(anchor, str) or not anchor or source.count(anchor) != 1:
                    raise ValueError(f"missing or ambiguous argument anchor: {number}")
                start = source.index(anchor)
                end = start + len(anchor)
                relative = Path(selector["path"])
                if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] != "text":
                    raise ValueError(f"invalid notice path: {number}")
                notice_root = (ROOT / "data/raw/notices" / row["procurement_id"]).resolve(strict=True)
                document_path = (notice_root / relative).resolve(strict=True)
                if not document_path.is_relative_to(notice_root):
                    raise ValueError(f"notice source outside pair: {number}")
                if str(relative) not in {path for _, path in source_entries(notice_root, complaint=False)}:
                    raise ValueError(f"not an extracted notice attachment: {number}")
                document_source = document_path.read_text(encoding="utf-8")
                first = selector.get("start")
                last = selector.get("end", first)
                if not isinstance(first, str) or not first or not isinstance(last, str) or not last:
                    raise ValueError(f"empty notice selector: {number}")
                if document_source.count(first) != 1:
                    raise ValueError(f"missing or ambiguous notice start: {number}")
                document_start = document_source.index(first)
                if last == first:
                    document_end = document_start + len(first)
                else:
                    document_end = document_source.find(last, document_start + len(first))
                    if document_end < 0:
                        raise ValueError(f"missing notice end: {number}")
                    document_end += len(last)
                if document_end - document_start > 1500:
                    raise ValueError(f"oversized notice fragment: {number}")
                document_hash = hashlib.sha256(document_source.encode("utf-8")).hexdigest()
            else:
                raise ValueError(f"ready pair has unsupported source status: {number}")
            source = complaint_path.read_text(encoding="utf-8")
            context_start = max(0, start - 350)
            context_end = min(len(source), end + 1400)
            document_source = document_path.read_text(encoding="utf-8")
            result.update(
                status="ready",
                complaint_argument=argument.strip(),
                argument_provenance={
                    "path": str(complaint_path),
                    "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                    "anchor_char_start": start,
                    "anchor_char_end": end,
                    "anchor_quote": source[start:end],
                    "context_char_start": context_start,
                    "context_char_end": context_end,
                    "context_quote": source[context_start:context_end],
                },
                fragment={
                    "fragment_id": "condition_1",
                    "role": "claim",
                    "path": str(document_path),
                    "char_start": document_start,
                    "char_end": document_end,
                    "quote": document_source[document_start:document_end],
                    "source_sha256": document_hash,
                },
            )
        else:
            raise ValueError(f"invalid review status for {number}: {entry['status']!r}")
        output.append(result)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path,
                        default=ROOT / "data/analysis/condition_pair_subset_new.jsonl")
    parser.add_argument("--review", type=Path,
                        default=ROOT / "data/analysis/argument_condition_review.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/argument_condition_pairs_new.jsonl")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.pairs.read_text(encoding="utf-8").splitlines()]
    review = json.loads(args.review.read_text(encoding="utf-8"))
    output = materialize(rows, review)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
        encoding="utf-8",
    )
    print(dict(Counter(row["status"] for row in output)))
    print(args.output)


if __name__ == "__main__":
    main()
