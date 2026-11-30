#!/usr/bin/env python3
"""Prepare local, source-linked candidates for manual complaint/notice review.

Matching text is only a screening aid: it must not assign an ``include`` label.
The output stays in gitignored data/analysis/ because it contains source quotes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
QUOTED = re.compile(r'[«“"]([^«»“”"]{40,700})[»”"]')
WORD = re.compile(r"\w+", re.UNICODE)
SHINGLE = 8
MIN_SHARED_WORDS = 18
EXCLUDED_SOURCE = (
    "разъяснен", "ответ на запрос", "решен", "предпис", "протокол",
    "сведен", "письм", "отзыв",
)
EXCLUDED_COMPLAINT_SOURCE = (
    "решен", "предпис", "заключен", "увед", "возраж", "пояснен",
    "отзыв", "сведен", "протокол", "результ", "рассмотрен",
)
BOILERPLATE = (
    "о контрактной системе", "обеспечения государственных и муниципальных нужд",
    "о закупках товаров работ услуг", "российской федерации",
)
CONDITION_WORD = re.compile(
    r"треб|долж|обязан|не допуска|не менее|не более|состав|предостав|"
    r"наличи|соответств|показател|характерист|лицензи|опыт|поставщик|"
    r"исполнител|участник|количеств|срок|обеспечен"
)


def normalized(text: str) -> str:
    return " ".join(match.group().casefold() for match in WORD.finditer(text))


def source_entries(directory: Path, *, complaint: bool) -> list[tuple[str, str]]:
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    entries = []
    for item in meta.get("extracted", []):
        source = str(item.get("source") or "")
        relative = item.get("text_path")
        if not isinstance(relative, str) or not (directory / relative).is_file():
            continue
        if complaint:
            filename = Path(source).name.casefold()
            if (
                "жалоб" not in filename
                or any(term in filename for term in EXCLUDED_COMPLAINT_SOURCE)
                or item.get("method") == "txt-fallback"
            ):
                continue
        elif (
            not source.startswith("files/")
            or item.get("method") in {"txt-fallback", "unsupported:not-pdf", "unsupported:xls"}
            or any(term in source.casefold() for term in EXCLUDED_SOURCE)
        ):
            continue
        entries.append((source, relative))
    if complaint and not entries:
        for item in meta.get("extracted", []):
            source = str(item.get("source") or "")
            filename = Path(source).name.casefold()
            relative = item.get("text_path")
            if (
                not source.startswith("files/")
                or not isinstance(relative, str)
                or not (directory / relative).is_file()
                or any(term in filename for term in EXCLUDED_COMPLAINT_SOURCE)
                or item.get("method") not in {"pdf", "pdf-ocr", "docx-md", "doc-lo", "odt", "txt"}
            ):
                continue
            opening = (directory / relative).read_text(encoding="utf-8", errors="replace")[:3000].casefold()
            if "жалоб" in opening and ("заказчик" in opening or "закупк" in opening):
                entries.append((source, relative))
    return entries


def raw_span(text: str, phrase: str) -> tuple[int, int] | None:
    """Resolve a normalized phrase back to exact source character offsets."""
    words = list(WORD.finditer(text))
    needle = phrase.split()
    if not needle:
        return None
    normalized_text = " ".join(word.group().casefold() for word in words)
    start = normalized_text.find(phrase)
    while start >= 0:
        end = start + len(phrase)
        if (start == 0 or normalized_text[start - 1] == " ") and (
            end == len(normalized_text) or normalized_text[end] == " "
        ):
            first = normalized_text.count(" ", 0, start)
            last = first + len(needle) - 1
            if last < len(words):
                return words[first].start(), words[last].end()
        start = normalized_text.find(phrase, start + 1)
    return None


def shared_spans(complaint_dir: Path, notice_dir: Path,
                 complaint_sources: list[tuple[str, str]],
                 notice_sources: list[tuple[str, str]]) -> list[dict]:
    """Find long verbatim token runs when the complaint uses no quotation marks."""
    index: dict[tuple[str, ...], list[tuple[str, list, int]]] = {}
    complaint_texts: dict[str, str] = {}
    for _, relative in complaint_sources:
        text = (complaint_dir / relative).read_text(encoding="utf-8", errors="replace")
        complaint_texts[relative] = text
        words = list(WORD.finditer(text))
        tokens = [word.group().casefold() for word in words]
        for start in range(len(words) - SHINGLE + 1):
            key = tuple(tokens[start:start + SHINGLE])
            slots = index.setdefault(key, [])
            if len(slots) < 2:
                slots.append((relative, words, start))
    found: list[tuple[int, dict]] = []
    seen: set[tuple[str, str]] = set()
    for source, relative in notice_sources:
        text = (notice_dir / relative).read_text(encoding="utf-8", errors="replace")
        words = list(WORD.finditer(text))
        tokens = [word.group().casefold() for word in words]
        for start in range(len(words) - SHINGLE + 1):
            key = tuple(tokens[start:start + SHINGLE])
            for claim_path, claim_words, claim_start in index.get(key, []):
                claim_text = complaint_texts[claim_path]
                count = SHINGLE
                while (start + count < len(words) and claim_start + count < len(claim_words)
                       and tokens[start + count] == claim_words[claim_start + count].group().casefold()):
                    count += 1
                if count < MIN_SHARED_WORDS:
                    continue
                phrase = " ".join(tokens[start:start + count])
                if not CONDITION_WORD.search(phrase) or any(term in phrase for term in BOILERPLATE):
                    continue
                signature = (source, phrase)
                if signature in seen:
                    continue
                seen.add(signature)
                doc_start, doc_end = words[start].start(), words[start + count - 1].end()
                claim_char_start = claim_words[claim_start].start()
                claim_char_end = claim_words[claim_start + count - 1].end()
                found.append((count, {
                    "match_kind": "shared_words",
                    "complaint_path": str(complaint_dir / claim_path),
                    "claim_char_start": claim_char_start,
                    "claim_char_end": claim_char_end,
                    "claim_quote": claim_text[claim_char_start:claim_char_end],
                    "document_source": source,
                    "document_path": str(notice_dir / relative),
                    "document_char_start": doc_start,
                    "document_char_end": doc_end,
                    "document_quote": text[doc_start:doc_end],
                    "document_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                }))
    found.sort(key=lambda item: (-item[0], item[1]["document_path"]))
    return [item for _, item in found[:12]]


def candidates_for_pair(complaint_dir: Path, notice_dir: Path) -> list[dict]:
    complaint_sources = source_entries(complaint_dir, complaint=True)
    notice_sources = source_entries(notice_dir, complaint=False)
    quotes: dict[str, tuple[str, int, int]] = {}
    for _, relative in complaint_sources:
        text = (complaint_dir / relative).read_text(encoding="utf-8", errors="replace")
        for match in QUOTED.finditer(text):
            phrase = normalized(match.group(1))
            if len(phrase) < 50 or any(term in phrase for term in BOILERPLATE):
                continue
            if not CONDITION_WORD.search(phrase):
                continue
            quotes.setdefault(phrase, (relative, match.start(1), match.end(1)))
    matches: list[tuple[str, str, str, str, int, int]] = []
    for source, relative in notice_sources:
        text = (notice_dir / relative).read_text(encoding="utf-8", errors="replace")
        norm_text = normalized(text)
        for phrase, (claim_path, claim_start, claim_end) in quotes.items():
            if phrase in norm_text:
                matches.append((phrase, source, relative, claim_path, claim_start, claim_end))
    matches.sort(key=lambda item: (-len(item[0]), item[2], item[0]))
    result = []
    for phrase, source, relative, claim_path, claim_start, claim_end in matches[:12]:
        text = (notice_dir / relative).read_text(encoding="utf-8", errors="replace")
        span = raw_span(text, phrase)
        if span is None:
            continue
        start, end = span
        claim_text = (complaint_dir / claim_path).read_text(encoding="utf-8", errors="replace")
        result.append({
            "match_kind": "quoted_text",
            "complaint_path": str(complaint_dir / claim_path),
            "claim_char_start": claim_start,
            "claim_char_end": claim_end,
            "claim_quote": claim_text[claim_start:claim_end],
            "document_source": source,
            "document_path": str(notice_dir / relative),
            "document_char_start": start,
            "document_char_end": end,
            "document_quote": text[start:end],
            "document_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
    if result:
        return result
    return shared_spans(complaint_dir, notice_dir, complaint_sources, notice_sources)


def prepare_rows(numbers: list[str], prefilter: dict[str, dict],
                 complaints: Path, notices: Path) -> list[dict]:
    rows = []
    for number in numbers:
        procurement_id = prefilter[number]["procurement_id"]
        complaint_dir = complaints / number
        notice_dir = notices / procurement_id
        if not (notice_dir / "meta.json").is_file():
            rows.append({
                "complaint_number": number,
                "procurement_id": procurement_id,
                "status": "hold",
                "reason": "missing_notice_download",
                "candidates": [],
            })
            continue
        rows.append({
            "complaint_number": number,
            "procurement_id": procurement_id,
            "status": "needs_review",
            "reason": "lexical_match_is_not_semantic_verification",
            "candidates": candidates_for_pair(complaint_dir, notice_dir),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers", type=Path,
                        default=ROOT / "data/analysis/complaint_condition_candidates.txt")
    parser.add_argument("--prefilter", type=Path,
                        default=ROOT / "data/analysis/complaint_condition_prefilter.jsonl")
    parser.add_argument("--complaints", type=Path, default=ROOT / "data/raw/fas")
    parser.add_argument("--notices", type=Path, default=ROOT / "data/raw/notices")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/condition_pair_review_candidates.jsonl")
    args = parser.parse_args()
    numbers = [line.strip() for line in args.numbers.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    prefilter = {row["complaint_number"]: row for row in
                 map(json.loads, args.prefilter.read_text(encoding="utf-8").splitlines())}
    if len(numbers) != len(set(numbers)):
        raise ValueError("duplicate complaint numbers")
    rows = prepare_rows(numbers, prefilter, args.complaints, args.notices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print("pairs:", len(rows), "with_candidates:", sum(bool(row["candidates"]) for row in rows),
          "candidate_count:", sum(len(row["candidates"]) for row in rows))
    print(args.output)


if __name__ == "__main__":
    main()
