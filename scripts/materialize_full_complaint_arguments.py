#!/usr/bin/env python3
"""Record complete, source-verifiable complaint arguments for the local benchmark.

Most complaints contain one substantive argument, so their body runs from the
complaint's argument heading to its request for relief. Explicitly separated
grounds use the section markers below. The output is a local review ledger;
the source text itself is never rewritten.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

if __package__:
    from scripts.prepare_article_condition_queries import suggested_span
else:
    from prepare_article_condition_queries import suggested_span

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"

# The old source for this case is the FAS decision's paraphrase of the
# complaint. Use the actual complaint enclosed in the same FAS case instead.
COMPLAINT_SOURCE_OVERRIDE = {
    "fas_2026_47000474": ("202600132247000474", "0108500000426004938.txt"),
}

# One source has no complaint/argument heading after its address block.
BODY_START_MARKERS = {
    "202600114959013323": "Государственное бюджетное общеобразовательное учреждение",
}

# These complaints contain independently numbered grounds. Keep the whole
# relevant ground, including its evidence and legal reasoning, up to the next
# ground. Markers are checked against the exact source document on each run.
SECTION_MARKERS = {
    "202600111374001057": ("3. В текстовом файле извещения", "На основании изложенного,"),
    "202600100161018030": ("__3.1. Неприменение национального режима.__", "__3.2. Требование товаров"),
    "202600100161018171": ("__Обжалуемые действия__", "__ПРОШУ:__"),
    "202600111747001511": ("__2. Неопределенность требования", "__3. Ограничение конкуренции"),
    "202600111747001573": ("2.1. Пункт 17", "2.2. Пункт 6"),
    "202600112704003198": ("__Довод 1.__", "__Довод 2.__"),
    "202600112704003230": ("__Довод 1.__", "__Довод 2.__"),
    "202600113223003846": ("# 2. Довод № 1.", "# 3. Довод № 2."),
    "202600114959013689": ("__ДОВОД 4.", "На основании вышеизложенного"),
    "202600116297003620": ("__Довод 1__", "__Довод 2__"),
    "202600116297003537": ("__Раздел 2.", "__Раздел 3."),
    "202600116297003546": ("__Класс потенциального риска__", "__Иные несоответствия документации__"),
    "202600116297003551": ("# 5 Не назван измеряемый элемент", "# 6 Не применена позиция КТРУ"),
    "202600116297003585": ("__Класс потенциального риска__", "__Метод стерилизации__"),
    "202600116297003612": ("1. __Прямое указание моделей", "1. __Незаконное требование к месту"),
    "202600116297003661": ("# 2 Неопределённость требований", "# 3 Расхождение количества"),
    "202600116297003726": ("По позиции __Урна:__", "На основании изложенного просим:"),
    "202600121671004529": ("6.2. Противоречие в указании", "6.3. Несогласованность срока"),
    "202600121671004525": ("__1. Технологическая невозможность", "__2. Некорректное определение"),
    "202600121671004777": ("__Доводы.__", "__Довод 2.__"),
    "202600125313001124": ("Нарушение третье. Раздел 9", "Нарушение четвертое."),
    "202600120047002618": ("3. Требование «Материал проводника", "4. Диапазон длины пункционной"),
    "202600125828001918": ("__Довод № 1.__", "__Довод № 2."),
    "202600125828001920": ("__Довод № 2.", "__Довод № 3."),
    "202600125828001922": ("__Довод № 1.", "__На основании вышеизложенного"),
    "202600125828001924": ("__Довод № 1.__", "__Довод № 2."),
    "202600125828001926": ("__Довод № 1.__", "__Довод № 2."),
    "202600130633001660": ("Нарушение первое. Проект контракта", "Нарушение второе."),
    "202600146382003236": ("__1. Требование к весу проектора", "__2. НМЦК по позиции"),
    "202600151003002311": ("## 2. Характеристика «Объем используемых", "__3. Характеристика «Диапазон паузы"),
    "202600187298008783": ("__Довод 3.", "__Довод 4."),
    "202600187298008598": ("Нарушение четвертое.", "Юридическое последствие нарушений"),
    "202600187298008878": ("Нарушение третье.", "Нарушение прав и законных интересов"),
    "fas_2026_33001402": ("Нарушение первое.", "Нарушение второе."),
}

BODY_START = re.compile(
    r"(?im)^\s*(?:__|#\s*)?\s*(?:доводы\s+жалобы|позиция\s+жалобы|"
    r"существо\s+(?:жалобы|нарушения)|суть\s+обжалуемых\s+действий)\s*[:_]*\s*$"
)
COMPLAINT_TITLE = re.compile(
    r"(?im)^\s*(?:__|#{1,6}\s*)?\s*(?:жалоба|ж\s+а\s+л\s+о\s+б\s+а)(?:__|\s|$)"
)


def relief_starts(source: str) -> list[int]:
    """Find requests and attachment headings without mistaking cited law for relief."""
    starts = []
    offset = 0
    for line in source.splitlines(keepends=True):
        plain = line.strip().strip("#_* ").strip().casefold()
        if (re.fullmatch(r"(?:прошу|просим)\s*:?(?:\s+уважаемую\s+комиссию:?)?", plain)
                or re.match(r"^на основании (?:выше)?изложенного.*\b(?:прошу|просим)\b", plain)
                or re.fullmatch(r"(?:\d+\.\s*)?просительная часть", plain)
                or re.fullmatch(r"приложени[яе]\s*:? ?", plain)):
            starts.append(offset)
        offset += len(line)
    return starts


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def marker_span(source: str, start_marker: str, end_marker: str) -> tuple[int, int]:
    start = source.find(start_marker)
    if start < 0 or source.find(start_marker, start + 1) >= 0:
        raise ValueError(f"missing or ambiguous start marker: {start_marker!r}")
    end = source.find(end_marker, start + len(start_marker))
    if end < 0:
        raise ValueError(f"missing end marker: {end_marker!r}")
    return start, end


def body_span(source: str, hint_start: int) -> tuple[int, int]:
    starts = [match.start() for match in BODY_START.finditer(source) if match.start() <= hint_start]
    if starts:
        start = starts[-1]
    else:
        titles = [match.start() for match in COMPLAINT_TITLE.finditer(source)
                  if match.start() <= hint_start]
        start = titles[-1] if titles else 0
    ends = [position for position in relief_starts(source) if position > hint_start]
    end = ends[0] if ends else len(source)
    return start, end


def build_rows(cases: list[dict], source_rows: dict[str, dict],
               adjudicated: dict[str, dict], prior_reviews: dict[str, dict]) -> list[dict]:
    rows = []
    for case in cases:
        case_id = case["case_id"]
        if case["source_cohort"] == "original_verified":
            original = json.loads(Path(case["provenance"]["old_case_path"]).read_text(encoding="utf-8"))
            old_span = original["complaint_argument_source"]
            source_path = ROOT / old_span["path"]
            hint_start = old_span["char_start"]
        else:
            source_row = source_rows[case_id]
            source_path = Path(source_row["complaint_source"])
            provenance = source_row.get("argument_provenance")
            adjudication_span = adjudicated.get(case_id, {}).get("complaint_argument_source_span")
            prior = prior_reviews.get(case_id, {})
            source_hint = source_path.read_text(encoding="utf-8")
            if provenance:
                hint_start = provenance["anchor_char_start"]
            elif adjudication_span:
                hint_start = adjudication_span["char_start"]
            elif "char_start" in prior:
                hint_start = prior["char_start"]
            else:
                hint_start = suggested_span(
                    source_hint, case["input"]["complaint_argument"], None)[0]
        if case_id in COMPLAINT_SOURCE_OVERRIDE:
            folder, filename = COMPLAINT_SOURCE_OVERRIDE[case_id]
            matches = [path for path in (ROOT / "data/raw/fas" / folder / "text").rglob("*.txt")
                       if path.name.endswith(filename)]
            if len(matches) != 1:
                raise ValueError(f"actual complaint source is missing or ambiguous: {case_id}")
            source_path = matches[0]
        source = source_path.read_text(encoding="utf-8")
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if case_id not in COMPLAINT_SOURCE_OVERRIDE and case["source_cohort"] == "original_verified":
            if source[old_span["char_start"]:old_span["char_end"]] != old_span["quote"]:
                raise ValueError(f"changed original complaint source: {case_id}")
        if case_id in SECTION_MARKERS:
            start, end = marker_span(source, *SECTION_MARKERS[case_id])
            rule = "numbered_ground"
        else:
            start, end = body_span(source, hint_start)
            rule = "complaint_body"
            if case_id in BODY_START_MARKERS:
                marker = BODY_START_MARKERS[case_id]
                matches = [match.start() for match in re.finditer(re.escape(marker), source)]
                if len(matches) != 1 or matches[0] > hint_start:
                    raise ValueError(f"missing or ambiguous body start: {case_id}")
                start = matches[0]
                rule = "complaint_body_after_header"
        if not 0 <= start < end <= len(source) or not source[start:end].strip():
            raise ValueError(f"invalid full argument span: {case_id}")
        rows.append({"case_id": case_id, "path": str(source_path.resolve()),
                     "source_sha256": digest,
                     "char_start": start, "char_end": end, "selection_rule": rule})
    return rows


def main() -> None:
    cases = read_jsonl(ANALYSIS / "simple_scenario_combined.jsonl")
    if len(cases) != 189 or len({row["case_id"] for row in cases}) != 189:
        raise ValueError("expected 189 distinct cases")
    source_rows = {row["complaint_number"]: row for row in read_jsonl(
        ANALYSIS / "simple_article_review.jsonl")}
    adjudicated = {row["complaint_number"]: row for row in read_jsonl(
        ANALYSIS / "argument_norm_adjudication_batch2.jsonl")}
    old_review = {row["case_id"]: row for row in read_jsonl(
        ANALYSIS / "article_condition_raw_review.jsonl")}
    rows = build_rows(cases, source_rows, adjudicated, old_review)
    output = ANALYSIS / "article_condition_full_argument_review.jsonl"
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                      encoding="utf-8")
    print(json.dumps({"cases": len(rows), "numbered_ground": sum(
        row["selection_rule"] == "numbered_ground" for row in rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
