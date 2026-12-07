#!/usr/bin/env python3
"""Align m700 window offsets to the raw law text without changing chunk text or IDs.

The original m700 snapshot remains untouched for historical experiment hashes.
Only window offsets are corrected; whole point/part spans already use raw offsets.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITION = ROOT / "data/law/2026-08-04"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def nonspace_alignment(unit: dict, raw: str) -> tuple[list[int], list[int]]:
    text = unit["text"]
    source = raw[unit["char_start"]:unit["char_end"]]
    normalized = [i for i, char in enumerate(text) if not char.isspace()]
    original = [i for i, char in enumerate(source) if not char.isspace()]
    if "".join(text[i] for i in normalized) != "".join(source[i] for i in original):
        raise ValueError(f"cannot align norm to source: {unit['norm_id']}")
    return normalized, original


def align(chunks: list[dict], units: list[dict], raw: str) -> tuple[list[dict], dict]:
    by_id = {unit["norm_id"]: unit for unit in units}
    if len(by_id) != len(units):
        raise ValueError("duplicate norm ID")
    alignments: dict[str, tuple[list[int], list[int]]] = {}
    result = []
    shifts = Counter()
    for chunk in chunks:
        item = dict(chunk)
        if item["chunking"] == "window":
            if len(item["norm_ids"]) != 1:
                raise ValueError(f"window with multiple IDs: {item['chunk_id']}")
            unit = by_id[item["norm_ids"][0]]
            norm_id = unit["norm_id"]
            if norm_id not in alignments:
                alignments[norm_id] = nonspace_alignment(unit, raw)
            normalized, original = alignments[norm_id]
            left = item["char_start"] - unit["char_start"]
            right = left + len(item["text"])
            if unit["text"][left:right] != item["text"]:
                raise ValueError(f"window does not match normalized parent: {item['chunk_id']}")
            first = bisect_left(normalized, left)
            last = bisect_left(normalized, right) - 1
            if first > last:
                raise ValueError(f"empty window: {item['chunk_id']}")
            start = unit["char_start"] + original[first]
            end = unit["char_start"] + original[last] + 1
            if "".join(raw[start:end].split()) != "".join(item["text"].split()):
                raise ValueError(f"corrected source span differs: {item['chunk_id']}")
            shifts[(start - item["char_start"], end - item["char_end"])] += 1
            item["char_start"], item["char_end"] = start, end
        result.append(item)
    if len({item["chunk_id"] for item in result}) != len(result):
        raise ValueError("duplicate chunk ID")
    meta = {
        "chunks": len(result),
        "windows": sum(item["chunking"] == "window" for item in result),
        "windows_with_changed_offset": sum(count for shift, count in shifts.items() if shift != (0, 0)),
        "max_start_shift": max((shift[0] for shift in shifts), default=0),
        "max_end_shift": max((shift[1] for shift in shifts), default=0),
        "text_and_norm_ids_unchanged": all(
            before["text"] == after["text"] and before["norm_ids"] == after["norm_ids"]
            for before, after in zip(chunks, result, strict=True)),
    }
    return result, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--out", type=Path, default=EDITION / "chunks_structural_m700_source_offsets.jsonl")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(args.edition_dir.resolve()):
        raise ValueError("corrected corpus must stay in the edition directory")
    chunks = read_jsonl(args.edition_dir / "chunks_structural_m700.jsonl")
    units = read_jsonl(args.edition_dir / "norm_units.jsonl")
    raw = (args.edition_dir / "full_text.txt").read_text(encoding="utf-8")
    aligned, meta = align(chunks, units, raw)
    args.out.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in aligned),
                        encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
