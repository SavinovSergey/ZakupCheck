"""Read-only XLSX extraction with stable sheet/cell provenance.

CSV is a sparse cell table (row, cell, value), one file per worksheet. This
avoids inventing headers or losing coordinates from irregular procurement forms.
The original workbook remains the authoritative source.
"""

from __future__ import annotations

import csv
from datetime import date, datetime, time
import os
from pathlib import Path
import tempfile


MAX_NONEMPTY_ROWS_PER_SHEET = 100_000
MAX_NONEMPTY_CELLS = 1_000_000
MAX_TEXT_CHARS = 20_000_000


def _cell_text(value: object) -> str:
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return str(value)


def extract_xlsx(path: Path, *, csv_dir: Path | None = None) -> tuple[str, list[dict]]:
    """Return searchable row text and optional CSV sheet records.

    Formula cells use the workbook's cached value; no formula is executed.
    Cells without a cached value are absent from the extracted text.
    """
    try:
        from openpyxl import load_workbook  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Для XLSX нужен openpyxl: pip install 'zakup-check[fas]'") from exc

    workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    lines: list[str] = []
    sheet_records: list[dict] = []
    cell_count = 0
    char_count = 0
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if csv_dir is not None:
            csv_dir.parent.mkdir(parents=True, exist_ok=True)
            temp_dir = tempfile.TemporaryDirectory(prefix="xlsx-", dir=csv_dir.parent)
        for sheet_index, sheet in enumerate(workbook.worksheets, start=1):
            sheet_name = sheet.title.replace("\n", " ").strip()
            csv_path = Path(temp_dir.name) / f"sheet_{sheet_index:03d}.csv" if temp_dir else None
            csv_file = csv_path.open("w", newline="", encoding="utf-8") if csv_path else None
            try:
                writer = csv.writer(csv_file) if csv_file else None
                if writer:
                    writer.writerow(["row", "cell", "value"])
                nonempty_rows = 0
                for row_index, row in enumerate(sheet.iter_rows(), start=1):
                    cells: list[str] = []
                    for cell in row:
                        if cell.value is None or cell.value == "":
                            continue
                        cell_count += 1
                        if cell_count > MAX_NONEMPTY_CELLS:
                            raise ValueError(f"XLSX exceeds {MAX_NONEMPTY_CELLS} nonempty cells")
                        value = _cell_text(cell.value)
                        coordinate = cell.coordinate
                        cells.append(f"{coordinate}: {value}")
                        if writer:
                            writer.writerow([cell.row, coordinate, value])
                    if cells:
                        nonempty_rows += 1
                        if nonempty_rows > MAX_NONEMPTY_ROWS_PER_SHEET:
                            raise ValueError(
                                f"XLSX sheet exceeds {MAX_NONEMPTY_ROWS_PER_SHEET} nonempty rows: {sheet_name}"
                            )
                        line = f"Лист «{sheet_name}», строка {row_index}: " + " | ".join(cells)
                        char_count += len(line)
                        if char_count > MAX_TEXT_CHARS:
                            raise ValueError(f"XLSX extraction exceeds {MAX_TEXT_CHARS} characters")
                        lines.append(line)
                sheet_records.append({
                    "sheet_index": sheet_index,
                    "sheet_name": sheet.title,
                    "nonempty_rows": nonempty_rows,
                    "csv_name": csv_path.name if csv_path else None,
                })
            finally:
                if csv_file:
                    csv_file.close()
        if csv_dir is not None and temp_dir is not None:
            csv_dir.mkdir(parents=True, exist_ok=True)
            for record in sheet_records:
                name = record["csv_name"]
                assert isinstance(name, str)
                os.replace(Path(temp_dir.name) / name, csv_dir / name)
                record["csv_path"] = str(csv_dir / name)
        return "\n".join(lines), sheet_records
    finally:
        workbook.close()
        if temp_dir is not None:
            temp_dir.cleanup()
