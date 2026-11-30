#!/usr/bin/env python3
"""Offline XLSX -> per-sheet CSV and searchable text for downloaded notices.

Reads a batch report to limit work to its linked notices. Never changes the
original workbooks; detailed paths and results stay in gitignored data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ingest.fas.download import _rebuild_combined  # noqa: E402
from ingest.fas.xlsx import extract_xlsx  # noqa: E402


def notice_dirs_from_report(path: Path) -> list[Path]:
    paths: set[Path] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        paths.update(Path(item) for item in row.get("notice_dirs", []))
    return sorted(paths)


def process_notice(out_dir: Path) -> list[dict]:
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    existing = {item.get("source"): item for item in meta.get("extracted", [])
                if isinstance(item, dict)}
    replacements: dict[str, dict] = {}
    removed_prefixes: set[str] = set()
    results: list[dict] = []
    for path in sorted((out_dir / "files").rglob("*.xlsx")):
        if not path.is_file() or any(part.lower().endswith(".xlsx_unpacked") for part in path.parts):
            continue
        source = path.relative_to(out_dir).as_posix()
        key = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        prior = existing.get(source) or {}
        if prior.get("method") == "xlsx-csv" and prior.get("source_sha256") == digest:
            csv_records = prior.get("sheets") or []
            if isinstance(prior.get("text_path"), str) and (out_dir / prior["text_path"]).is_file() and all(
                isinstance(item.get("csv_path"), str) and (out_dir / item["csv_path"]).is_file()
                for item in csv_records
            ):
                results.append({"notice": out_dir.name, "source": source, "status": "cached"})
                continue
        try:
            csv_dir = out_dir / "tables" / key
            text, sheets = extract_xlsx(path, csv_dir=csv_dir)
            text_path = out_dir / "text/spreadsheets" / f"{key}.txt"
            text_path.parent.mkdir(parents=True, exist_ok=True)
            text_path.write_text(text + "\n", encoding="utf-8")
            replacements[source] = {
                "source": source,
                "text_path": text_path.relative_to(out_dir).as_posix(),
                "method": "xlsx-csv",
                "chars": len(text),
                "source_sha256": digest,
                "sheets": [
                    {**sheet, "csv_path": Path(sheet["csv_path"]).relative_to(out_dir).as_posix()}
                    for sheet in sheets
                ],
            }
            if prior.get("method") == "archive:zip" and isinstance(prior.get("unpacked_to"), str):
                removed_prefixes.add(prior["unpacked_to"].rstrip("/") + "/")
            results.append({"notice": out_dir.name, "source": source, "status": "converted",
                            "sheets": len(sheets), "chars": len(text)})
        except Exception as exc:  # noqa: BLE001 — continue with other workbooks
            results.append({"notice": out_dir.name, "source": source, "status": "error",
                            "error": str(exc)})
    resolved_sources = {
        row["source"] for row in results if row["status"] in {"cached", "converted"}
    }
    old_notes = meta.get("notes", [])
    notes = [
        note for note in old_notes
        if not (
            isinstance(note, str)
            and "Для XLSX нужен openpyxl" in note
            and any(note.startswith(f"extract failed: {source}:") for source in resolved_sources)
        )
    ]
    if replacements or notes != old_notes:
        updated: list[dict] = []
        seen: set[str] = set()
        for item in meta.get("extracted", []):
            source = str(item.get("source", ""))
            if any(source.startswith(prefix) for prefix in removed_prefixes):
                continue
            if source in replacements:
                if source not in seen:
                    updated.append(replacements[source])
                    seen.add(source)
            else:
                updated.append(item)
        updated.extend(record for source, record in replacements.items() if source not in seen)
        meta["extracted"] = updated
        meta["notes"] = notes
        temp = meta_path.with_suffix(".xlsx-backfill.tmp")
        temp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, meta_path)
        if replacements:
            _rebuild_combined(out_dir, updated)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-report", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/xlsx_backfill.jsonl")
    args = parser.parse_args()
    rows: list[dict] = []
    for out_dir in notice_dirs_from_report(args.batch_report):
        rows.extend(process_notice(out_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8")
    print("notices:", len(notice_dirs_from_report(args.batch_report)),
          "xlsx:", len(rows), "statuses:", dict(Counter(row["status"] for row in rows)))
    print(args.output)
    return 1 if any(row["status"] == "error" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
