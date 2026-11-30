#!/usr/bin/env python3
"""Offline prefilter of EIS complaints for the published-condition MVP.

The EIS field "Обжалуемые действия" is a coarse screening signal, not proof
that an individual argument has an exact locator in a procurement document.
Keep the case-level manifest and complaint summaries in gitignored data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
NOTICE_RE = re.compile(r"(?m)^Номер извещения\s*\n\s*(\d{18,19})\s*$")
ACTION_MARK = "Обжалуемые действия\n"
RESULT_MARK = "Результат рассмотрения жалобы\n"
UPHELD = "Признана обоснованной"


def load_queue(path: Path, *, start_after: str) -> list[str]:
    numbers: list[str] = []
    seen: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        number = raw.split("#", 1)[0].strip()
        if not number or number in seen:
            continue
        if not re.fullmatch(r"[0-9AАG]+", number, flags=re.I):
            raise ValueError(f"invalid complaint number: {number!r}")
        seen.add(number)
        numbers.append(number)
    if start_after not in seen:
        raise ValueError(f"start-after number is absent: {start_after}")
    return numbers[numbers.index(start_after) + 1 :]


def _field(text: str, mark: str) -> str | None:
    if mark not in text:
        return None
    value = text.split(mark, 1)[1].strip().split("\n", 1)[0].strip()
    return value or None


def classify_action(action: str | None) -> tuple[str, str]:
    if not action:
        return "hold", "missing_action"
    value = action.casefold()
    if "в части установленных положений извещения" in value:
        return "candidate", "published_notice_condition"
    if "комисси" in value and "при рассмотрении заявок" in value:
        return "exclude", "application_review"
    if "комисси" in value and "при оценке заявок" in value:
        return "exclude", "application_evaluation"
    if "оператора электронной площадки" in value:
        return "exclude", "platform_action"
    if "банков" in value or "вэб.рф" in value:
        return "exclude", "bank_action"
    if "при заключении контракта" in value:
        return "exclude", "contract_signing"
    return "hold", "unrecognized_action"


def inspect_complaint(number: str, raw_root: Path) -> dict:
    out_dir = raw_root / number
    card = out_dir / "text/card_information.txt"
    meta_path = out_dir / "meta.json"
    row: dict = {
        "complaint_number": number,
        "card_path": str(card),
        "meta_path": str(meta_path),
    }
    if not card.is_file() or not meta_path.is_file():
        row.update(status="hold", reason="missing_card_or_meta")
        return row
    text = card.read_text(encoding="utf-8")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    action = _field(text, ACTION_MARK)
    status, reason = classify_action(action)
    procurement = NOTICE_RE.search(text)
    row.update(
        status=status,
        reason=reason,
        eis_action=action,
        procurement_id=procurement.group(1) if procurement else None,
        complaint_upheld_on_card=UPHELD in text,
        has_result_section=RESULT_MARK in text,
        document_errors=sum(
            item.get("status") == "error"
            for item in meta.get("documents", [])
            if isinstance(item, dict)
        ),
        extraction_errors=sum(
            item.get("method") == "error"
            for item in meta.get("extracted", [])
            if isinstance(item, dict)
        ),
        has_complaint_text=any(
            "жалоб" in str(item.get("source", "")).casefold() and item.get("text_path")
            for item in meta.get("extracted", [])
            if isinstance(item, dict)
        ),
        has_decision_text=any(
            "решен" in str(item.get("source", "")).casefold() and item.get("text_path")
            for item in meta.get("extracted", [])
            if isinstance(item, dict)
        ),
    )
    if row["status"] == "candidate" and (
        not row["complaint_upheld_on_card"] or not row["procurement_id"]
    ):
        row["status"] = "hold"
        row["reason"] = "missing_upheld_status_or_procurement_id"
    if row["status"] == "candidate" and (
        row["document_errors"] or row["extraction_errors"]
    ):
        row["status"] = "hold"
        row["reason"] = "incomplete_complaint_files"
    return row


def build_rows(numbers: list[str], raw_root: Path) -> list[dict]:
    if not numbers or len(numbers) != len(set(numbers)):
        raise ValueError("queue must contain unique complaint numbers")
    return [inspect_complaint(number, raw_root) for number in numbers]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers-file", type=Path, default=ROOT / "evals/numbers_fas.txt")
    parser.add_argument("--start-after", required=True)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/fas")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "data/analysis/complaint_condition_prefilter.jsonl",
    )
    parser.add_argument(
        "--candidate-numbers", type=Path,
        default=ROOT / "data/analysis/complaint_condition_candidates.txt",
    )
    args = parser.parse_args()
    numbers = load_queue(args.numbers_file, start_after=args.start_after)
    rows = build_rows(numbers, args.raw_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.candidate_numbers.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    args.candidate_numbers.write_text(
        "".join(row["complaint_number"] + "\n" for row in rows if row["status"] == "candidate"),
        encoding="utf-8",
    )
    print("total:", len(rows), "status:", dict(Counter(row["status"] for row in rows)))
    print("reasons:", dict(Counter(row["reason"] for row in rows)))
    print(args.output)
    print(args.candidate_numbers)


if __name__ == "__main__":
    main()
