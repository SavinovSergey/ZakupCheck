from __future__ import annotations

import hashlib

import pytest

from scripts.prepare_article_condition_queries import align_word_boundaries, build_rows, sha, suggested_span


def test_source_span_expands_only_to_whole_words() -> None:
    source = "Перед условием лишняя лицензия после условия."
    start, end = align_word_boundaries(source, 3, 17)
    assert source[start:end] == "Перед условием лишняя"


def test_anchor_is_exact_and_stale_source_fails() -> None:
    source = "Вступление. Нарушено требование к лицензии на работы."
    anchor = {"anchor_char_start": 13, "anchor_char_end": 22,
              "anchor_quote": source[13:22], "source_sha256": sha(source)}
    start, end, score = suggested_span(source, "лицензия", anchor)
    assert source[start:end].find(anchor["anchor_quote"]) >= 0 and score == 1
    with pytest.raises(ValueError, match="changed"):
        suggested_span(source + "!", "лицензия", anchor)


def test_build_queries_only_exposes_argument_and_claim(tmp_path) -> None:
    complaint = tmp_path / "complaint.txt"
    complaint.write_text("Преамбула. Нарушена ст. 33: заказчик требует лишнюю лицензию.", encoding="utf-8")
    notice = tmp_path / "notice.txt"
    notice.write_text("Нужна лицензия на монтаж пожарной сигнализации.", encoding="utf-8")
    source = complaint.read_text(encoding="utf-8")
    anchor = "заказчик требует лишнюю лицензию"
    start = source.index(anchor)
    row = {
        "case_id": "c", "case_group_id": "g", "split": "dev", "source_cohort": "new_positive",
        "input": {"complaint_argument": "Лишняя лицензия"},
        "target": {"gold_articles": ["33"]},
        "pipeline_request": {"edition_id": "2026-08-04", "fragments": [
            {"role": "claim", "path": str(notice), "char_start": 0, "char_end": len(notice.read_text())},
        ]},
    }
    source_row = {"complaint_source": str(complaint), "argument_provenance": {
        "anchor_char_start": start, "anchor_char_end": start + len(anchor),
        "anchor_quote": anchor, "source_sha256": sha(source),
    }}
    item = build_rows([row], {}, {"c": source_row})[0]
    assert item["status"] == "verified_anchor"
    assert item["citation_group"] == "correct"
    assert "ст. 33" in item["raw_query"] and "ст. 33" not in item["blind_query"]
    assert "монтаж пожарной сигнализации" in item["raw_query"]
    assert "33" not in item["blind_query"]
    assert item["source"]["source_sha256"] == hashlib.sha256(complaint.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="stale reviewed source"):
        build_rows([row], {"c": {"source_sha256": "bad"}}, {"c": source_row})


def test_build_queries_keeps_multiple_verified_claim_fragments(tmp_path) -> None:
    complaint = tmp_path / "complaint.txt"
    complaint.write_text("Оспариваем два противоречивых условия извещения.", encoding="utf-8")
    notice = tmp_path / "notice.txt"
    notice.write_text("Первое условие. Второе условие.", encoding="utf-8")
    source = complaint.read_text(encoding="utf-8")
    notice_text = notice.read_text(encoding="utf-8")
    first = "Первое условие."
    second = "Второе условие."
    row = {
        "case_id": "c", "case_group_id": "g", "split": "holdout",
        "source_cohort": "new_positive", "target": {"gold_articles": ["33"]},
        "input": {"complaint_argument": source, "notice_fragment": {
            "path": str(notice), "quote": first,
            "source_sha256": sha(notice_text),
        }},
        "pipeline_request": {"edition_id": "2026-08-04", "fragments": [
            {"role": "claim", "path": str(notice), "char_start": 0,
             "char_end": len(first)},
            {"role": "claim", "path": str(notice),
             "char_start": notice_text.index(second), "char_end": len(notice_text)},
        ]},
    }
    source_row = {"complaint_source": str(complaint), "argument_provenance": {
        "anchor_char_start": 0, "anchor_char_end": len(source),
        "anchor_quote": source, "source_sha256": sha(source),
    }}
    query = build_rows([row], {}, {"c": source_row})[0]
    assert first in query["blind_query"] and second in query["blind_query"]
    assert not query["blind_truncated"]
