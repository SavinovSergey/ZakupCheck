#!/usr/bin/env python3
"""Prepare a LOCAL, unreviewed candidate for a reproducible article-RRF release.

This does not anonymize complaint/notice text and must not publish anything.
The output stays under gitignored data/public/ until reviewed by a human.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
PUBLIC = ROOT / "data/public"
CORPUS_SHA256 = "c8287339c1139fda5853322658c3909121f3b7dbd14aff99c49146ab71a610df"
SUMMARIES_SHA256 = "d0fca983b02b01a1207da3dc0be012462d93e3bed8efa514d1ec099377519749"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_rows(source: Path) -> list[dict]:
    all_rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = sorted((row for row in all_rows if row["split"] == "dev"), key=lambda row: row["case_id"])
    if len(rows) != 139 or len({row["case_id"] for row in rows}) != 139:
        raise ValueError("expected 139 unique dev cases")
    groups = {value: f"group_{index:03d}" for index, value in enumerate(
        sorted({row["case_group_id"] for row in rows}), 1)}
    output = []
    for index, row in enumerate(rows, 1):
        if row["edition_id"] != "2026-08-04" or not row["raw_query"] or not row["blind_query"]:
            raise ValueError("unexpected edition or empty query")
        output.append({
            "case_id": f"dev_{index:03d}", "case_group_id": groups[row["case_group_id"]],
            "split": "dev", "edition_id": row["edition_id"],
            "gold_articles": row["gold_articles"],
            "blind_query": row["blind_query"], "raw_query": row["raw_query"],
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--summaries", type=Path, default=ANALYSIS / "article_summaries_deepseek.jsonl")
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/law/2026-08-04-frozen/norm_units.jsonl")
    parser.add_argument("--out-dir", type=Path, default=PUBLIC / "article_rrf_unreviewed")
    args = parser.parse_args()
    if not args.out_dir.resolve().is_relative_to(PUBLIC.resolve()):
        raise ValueError("unreviewed output must stay under gitignored data/public/")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError("candidate directory is not empty; refusing overwrite")
    if sha256(args.corpus) != CORPUS_SHA256 or sha256(args.summaries) != SUMMARIES_SHA256:
        raise ValueError("corpus or summaries differ from frozen run")
    rows = prepare_rows(args.queries)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    queries_file = args.out_dir / "dev_queries.jsonl"
    queries_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    shutil.copyfile(args.corpus, args.out_dir / "norm_units.jsonl")
    shutil.copyfile(args.summaries, args.out_dir / "article_summaries.jsonl")
    manifest = {
        "status": "UNREVIEWED_DO_NOT_PUBLISH",
        "split": "dev", "case_count": len(rows),
        "group_count": len({row["case_group_id"] for row in rows}),
        "source_queries_sha256": sha256(args.queries),
        "files": {name: sha256(args.out_dir / name) for name in
                  ("dev_queries.jsonl", "norm_units.jsonl", "article_summaries.jsonl")},
        "dense_model": "Roflmax/bge-m3-russian-legal",
        "dense_revision": "9bbbe3234850a9a5cdd3aeb62b9dbc1eb1f2563f",
        "note": "Exact dev queries may contain personal or procurement details. Human privacy/licensing review required.",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(rows)} dev cases in {args.out_dir}; UNREVIEWED, DO NOT PUBLISH")


if __name__ == "__main__":
    main()
