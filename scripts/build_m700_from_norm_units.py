#!/usr/bin/env python3
"""Reconstruct structural m700 chunks from an existing NormUnit snapshot."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ingest.law.corpus import sliding_windows  # noqa: E402
from schemas.corpus import Chunk, NormUnit  # noqa: E402


def build(units: list[NormUnit], *, max_chunk: int = 700, overlap: int = 200) -> list[Chunk]:
    by_article: dict[str, list[NormUnit]] = defaultdict(list)
    for unit in units:
        by_article[unit.article].append(unit)
    chunks: list[Chunk] = []

    def add(kind: str, text: str, start: int, end: int, ids: list[str]) -> None:
        edition = units[0].edition_id
        chunks.append(Chunk(
            chunk_id=f"chk_{edition}_{len(chunks) + 1:05d}", edition_id=edition,
            chunking=kind, text=text, char_start=start, char_end=end,
            norm_ids=ids, max_chunk=max_chunk, article_title_prefix=False,
        ))

    def windows(unit: NormUnit, ids: list[str]) -> None:
        for start, end, text in sliding_windows(unit.text, unit.char_start, max_chunk, overlap):
            add("window", text, start, end, ids)

    for article in (unit for unit in units if unit.level == "article"):
        children = by_article[article.article]
        parts = [unit for unit in children if unit.level == "part"]
        if not parts:
            if not article.is_retrieval_unit or article.is_repealed:
                continue
            header, separator, body = article.text.partition("\n\n")
            if not separator or not body.strip():
                raise ValueError(f"Article body cannot be recovered: {article.norm_id}")
            body = "\n".join(body.split("\n\n")).strip()
            start = article.char_start + len(header) + len(separator)
            if len(body) <= max_chunk:
                add("article", body, start, article.char_end, [article.norm_id])
            else:
                for left, right, text in sliding_windows(body, start, max_chunk, overlap):
                    add("window", text, left, right, [article.norm_id])
            continue
        for part in parts:
            points = [unit for unit in children if unit.level == "point"
                      and unit.parent_norm_id == part.norm_id]
            if len(part.text) <= max_chunk:
                add("part", part.text, part.char_start, part.char_end,
                    [part.norm_id, *(point.norm_id for point in points)])
            elif points:
                for point in points:
                    if len(point.text) <= max_chunk:
                        add("point", point.text, point.char_start, point.char_end, [point.norm_id])
                    else:
                        windows(point, [point.norm_id])
            else:
                windows(part, [part.norm_id])
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-against", type=Path)
    args = parser.parse_args()
    units = [NormUnit.model_validate_json(line) for line in
             args.units.read_text(encoding="utf-8").splitlines() if line]
    chunks = build(units)
    payload = "".join(chunk.model_dump_json() + "\n" for chunk in chunks)
    if args.verify_against and payload != args.verify_against.read_text(encoding="utf-8"):
        raise ValueError("Reconstructed chunks differ from reference artifact")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    print(f"wrote {len(chunks)} chunks to {args.out}")


if __name__ == "__main__":
    main()
