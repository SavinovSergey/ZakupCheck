"""XLSX is a workbook, not a generic ZIP; CSV retains cell coordinates."""

from __future__ import annotations

import csv
from pathlib import Path
import zipfile

from ingest.fas.download import guess_filename, would_be_bin
from ingest.fas.extract import sniff_format
from ingest.fas.xlsx import extract_xlsx


def _sample_xlsx(path: Path, *, distant_empty_row: bool = False) -> None:
    trailing_row = '<row r="1048576"/>' if distant_empty_row else ''
    parts = {
        "[Content_Types].xml": (
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '</Types>'
        ),
        "_rels/.rels": (
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>'
        ),
        "xl/workbook.xml": (
            '<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Условия" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/></Relationships>'
        ),
        "xl/worksheets/sheet1.xml": (
            '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="2"><c r="B2" t="inlineStr"><is><t>Требование лицензии</t></is></c>'
            f'<c r="D2"><v>5</v></c></row>{trailing_row}</sheetData></worksheet>'
        ),
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in parts.items():
            archive.writestr(name, value)


def test_xlsx_detection_and_filename(tmp_path: Path) -> None:
    path = tmp_path / "conditions.xlsx"
    _sample_xlsx(path)
    assert sniff_format(path) == "xlsx"
    assert guess_filename("https://example.test/file.html", "conditions.xlsx", "application/download", 1) == "conditions.xlsx"
    assert not would_be_bin("https://example.test/file.html", "conditions.xlsx", "application/download")


def test_xlsx_extraction_preserves_sheet_and_cells(tmp_path: Path) -> None:
    path = tmp_path / "conditions.xlsx"
    _sample_xlsx(path)
    text, sheets = extract_xlsx(path, csv_dir=tmp_path / "csv")
    assert "Лист «Условия», строка 2: B2: Требование лицензии | D2: 5" in text
    assert len(sheets) == 1
    with Path(sheets[0]["csv_path"]).open(newline="", encoding="utf-8") as handle:
        assert list(csv.reader(handle)) == [
            ["row", "cell", "value"],
            ["2", "B2", "Требование лицензии"],
            ["2", "D2", "5"],
        ]


def test_xlsx_ignores_distant_empty_formatted_row(tmp_path: Path) -> None:
    path = tmp_path / "distant-empty-row.xlsx"
    _sample_xlsx(path, distant_empty_row=True)
    text, sheets = extract_xlsx(path)
    assert "Требование лицензии" in text
    assert sheets[0]["nonempty_rows"] == 1
