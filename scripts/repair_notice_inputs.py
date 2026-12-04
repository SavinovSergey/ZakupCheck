#!/usr/bin/env python3
"""Repair source-verified notice spans used by the local 189-case benchmark.

The input ledgers and raw notices are gitignored. Every change below is anchored
to the existing quote and to text in the same source file. Run before rebuilding
the simple-article and combined datasets. Re-running is idempotent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
NOTICES = ROOT / "data/raw/notices"
sys.path.insert(0, str(ROOT / "src"))
from index.article_condition import blind_argument  # noqa: E402


# Extend a clipped field name through its value, or a clipped list through the
# last disputed item. Markers must occur after the already verified quote.
EXTEND_END = {
    "202600111747001573": "K20: ≥ 70 | L20: %",
    "202600112704003230": "≥ 3.4  Гигагерц",
    "202600120047002343": "Показатель определяет профиль катетера, совместимость с другими инструментами",
    "202600120047002401": "≥ 2  Штука",
    "202600132489020467": "Катетер для санации.",
    "202600132489020528": "I48: не менее 3 | K48: шт",
    "202600112704003198": "≤ 120  Ватт",  # holdout: retain the unit
    "202600187300000569": "требованиям заказчика.",  # holdout
    "fas_2026_89016281": "Монтаж, техническое обслуживание и ремонт первичных средств пожаротушения",
}

# These fragments are premises of the disputed condition, not incidental
# background. They must be available to retrieval and as source citations.
PROMOTE_CONTEXT = {
    "202600114959013771",
    "202600120047002401",
    "202600132925001585",
    "202600135205001770",
    "202600135205001793",
    "202600187298008445",
    "202600187298008615",
    "202600187298008659",
    "202600187300000565",
    "202600116297003507",  # holdout
    "202600141091000728",  # holdout
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    if path.resolve().parent != ANALYSIS.resolve() or path.suffix != ".jsonl":
        raise ValueError(f"refusing to write outside analysis ledgers: {path}")
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def notice_source(fragment: dict) -> tuple[Path, str]:
    path = Path(fragment["path"])
    if not path.is_absolute():
        path = (ROOT / path) if path.parts[:3] == ("data", "raw", "notices") else (NOTICES / path)
    path = path.resolve(strict=True)
    if not path.is_relative_to(NOTICES.resolve(strict=True)):
        raise ValueError(f"notice path outside root: {path}")
    source = path.read_text(encoding="utf-8")
    start, end = fragment["char_start"], fragment["char_end"]
    if (source[start:end] != fragment["quote"]
            or hashlib.sha256(source.encode()).hexdigest() != fragment["source_sha256"]):
        raise ValueError(f"stale notice locator: {path}")
    return path, source


def extend(fragment: dict, marker: str, *, start_marker: str | None = None) -> bool:
    _, source = notice_source(fragment)
    start, old_end = fragment["char_start"], fragment["char_end"]
    if start_marker is not None:
        if not source.startswith(start_marker, start):
            earlier = source.rfind(start_marker, max(0, start - 300), start + 1)
            if earlier < 0:
                raise ValueError(f"start marker absent: {start_marker}")
            start = earlier
    marker_pattern = re.compile(re.escape(marker).replace(r"\ ", r"\s+"))
    match = marker_pattern.search(source, fragment["char_start"])
    if match is None:
        # Already repaired, or the source differs from the reviewed version.
        if marker_pattern.search(fragment["quote"]) and start == fragment["char_start"]:
            return False
        raise ValueError(f"end marker absent after quote: {marker}")
    end = match.end()
    if end <= old_end and start == fragment["char_start"]:
        return False
    if end - start > 10000:
        raise ValueError(f"unexpectedly broad notice span: {end - start}")
    fragment.update(char_start=start, char_end=end, quote=source[start:end])
    return True


def repair() -> dict[str, int]:
    changed = {"spans": 0, "promoted": 0, "added": 0, "complaint": 0}
    locations = {
        "argument_condition_pairs_new.jsonl": "fragment",
        "argument_norm_adjudication_batch2.jsonl": "notice_fragment",
        "document_condition_subset.jsonl": "fragments",
    }
    seen: set[str] = set()
    for filename, field in locations.items():
        path = ANALYSIS / filename
        rows = read_jsonl(path)
        touched = False
        for row in rows:
            case_id = row.get("complaint_number", row.get("case_id"))
            if case_id in EXTEND_END:
                fragments = row[field] if field == "fragments" else [row.get(field)]
                fragment = next((f for f in fragments if f and f.get("role", "claim") == "claim"), None)
                if fragment is None:
                    raise ValueError(f"no claim: {case_id}")
                start_marker = "объём буферной ёмкости" if case_id == "202600187300000569" else None
                if extend(fragment, EXTEND_END[case_id], start_marker=start_marker):
                    changed["spans"] += 1
                    touched = True
                seen.add(case_id)
            if case_id in PROMOTE_CONTEXT:
                for fragment in row.get("notice_additional_fragments", []):
                    notice_source(fragment)
                    if fragment.get("role") != "claim":
                        fragment["role"] = "claim"
                        changed["promoted"] += 1
                        touched = True
                seen.add(case_id)
            if case_id == "202600116297003507":
                # The third item demonstrates that the lot also contains a
                # non-medical good, beyond the two medical devices above.
                additions = row["notice_additional_fragments"]
                if not any("Управляющий компьютер с монитором" in f["quote"] for f in additions):
                    primary = row["notice_fragment"]
                    notice_path, source = notice_source(primary)
                    match = re.search(r"26\.20\.15\.170\s+Управляющий компьютер с монитором", source)
                    if match is None:
                        raise ValueError("holdout non-medical item absent")
                    additions.append({
                        "path": str(notice_path), "char_start": match.start(), "char_end": match.end(),
                        "quote": source[match.start():match.end()],
                        "source_sha256": primary["source_sha256"],
                        "review_status": "manually_verified_source_locator", "role": "claim",
                    })
                    changed["added"] += 1
                    touched = True
        if touched:
            write_jsonl(path, rows)
    if seen != set(EXTEND_END) | PROMOTE_CONTEXT:
        raise ValueError(f"missing correction cases: {sorted((set(EXTEND_END) | PROMOTE_CONTEXT) - seen)}")

    # One original complaint source span ended inside "ст. 52 ГрК" and lost
    # the price and subject-matter argument. Keep the exact source quotation.
    case_path = ROOT / "evals/cases/fas_2026_59011823.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    span = case["complaint_argument_source"]
    source = (ROOT / span["path"]).read_text(encoding="utf-8")
    if source[span["char_start"]:span["char_end"]] != span["quote"]:
        raise ValueError("stale original complaint span")
    marker = "ограничивает конкуренцию установив незаконное требование о наличии у участников членства в СРО."
    if marker not in span["quote"]:
        end = source.find(marker, span["char_end"])
        if end < 0:
            raise ValueError("complaint end marker absent")
        span["char_end"] = end + len(marker)
        span["quote"] = source[span["char_start"]:span["char_end"]]
        case["complaint_argument_raw"] = span["quote"]
        case["complaint_argument_blind"] = blind_argument(span["quote"])
        case_path.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        changed["complaint"] += 1
    return changed


if __name__ == "__main__":
    print(json.dumps(repair(), ensure_ascii=False))
