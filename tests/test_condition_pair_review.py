"""Offline invariants for complaint/notice condition review."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.prepare_condition_pair_review import candidates_for_pair, prepare_rows, raw_span, source_entries
from scripts import materialize_condition_pair_review as review


def _meta(path: Path, source: str, relative: str) -> None:
    (path / "meta.json").write_text(json.dumps({"extracted": [
        {"source": source, "text_path": relative, "method": "docx-md"}
    ]}), encoding="utf-8")


def test_quote_candidate_retains_exact_source_spans(tmp_path: Path) -> None:
    complaint = tmp_path / "fas" / "123"
    notice = tmp_path / "notices" / "456"
    (complaint / "text").mkdir(parents=True)
    (notice / "text").mkdir(parents=True)
    claim = "Заказчик установил: «Участник закупки должен иметь действующую лицензию на монтаж сигнализации». Это избыточно."
    condition = "Пункт 2. Участник закупки должен иметь действующую лицензию на монтаж сигнализации."
    (complaint / "text/Жалоба.txt").write_text(claim, encoding="utf-8")
    (notice / "text/Требования.txt").write_text(condition, encoding="utf-8")
    _meta(complaint, "files/Жалоба.docx", "text/Жалоба.txt")
    _meta(notice, "files/Требования.docx", "text/Требования.txt")
    candidates = candidates_for_pair(complaint, notice)
    assert len(candidates) == 1
    row = candidates[0]
    assert row["match_kind"] == "quoted_text"
    assert claim[row["claim_char_start"]:row["claim_char_end"]] == row["claim_quote"]
    assert condition[row["document_char_start"]:row["document_char_end"]] == row["document_quote"]


def test_decision_text_is_not_used_as_complaint(tmp_path: Path) -> None:
    complaint = tmp_path / "fas" / "123"
    notice = tmp_path / "notices" / "456"
    (complaint / "text").mkdir(parents=True)
    (notice / "text").mkdir(parents=True)
    phrase = "Участник закупки должен иметь действующую лицензию на монтаж сигнализации"
    (complaint / "text/Решение.txt").write_text(f"Решение по жалобе: «{phrase}»", encoding="utf-8")
    (notice / "text/Требования.txt").write_text(phrase, encoding="utf-8")
    _meta(complaint, "files/Решение по жалобе.docx", "text/Решение.txt")
    _meta(notice, "files/Требования.docx", "text/Требования.txt")
    assert candidates_for_pair(complaint, notice) == []


def test_fas_notification_is_not_used_as_primary_complaint(tmp_path: Path) -> None:
    complaint = tmp_path / "fas"
    (complaint / "text").mkdir(parents=True)
    (complaint / "text/notification.txt").write_text(
        "УВЕДОМЛЕНИЕ о жалобе на закупку заказчика", encoding="utf-8"
    )
    _meta(complaint, "files/увед по жалобе.docx", "text/notification.txt")
    assert source_entries(complaint, complaint=True) == []


def test_materialization_keeps_unreviewed_on_hold_and_rejects_bad_quote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(review, "ROOT", tmp_path)
    complaint = tmp_path / "data/raw/fas/123/text"
    notice = tmp_path / "data/raw/notices/456/text"
    complaint.mkdir(parents=True)
    notice.mkdir(parents=True)
    (complaint / "claim.txt").write_text("Довод о лицензии", encoding="utf-8")
    (notice / "condition.txt").write_text("Требуется лицензия", encoding="utf-8")
    candidate = {
        "complaint_path": str(complaint / "claim.txt"),
        "claim_char_start": 0, "claim_char_end": 16,
        "claim_quote": "Довод о лицензии",
        "document_path": str(notice / "condition.txt"),
        "document_char_start": 0, "document_char_end": 18,
        "document_quote": "Требуется лицензия",
        "document_sha256": hashlib.sha256("Требуется лицензия".encode()).hexdigest(),
    }
    rows = [{"complaint_number": "123", "procurement_id": "456", "candidates": [candidate]}]
    assert review.materialize(rows, {"reviewed_include": {}, "reviewed_exclude": {}})[0]["status"] == "hold"
    assert review.materialize(rows, {"reviewed_include": {}, "reviewed_exclude": {}},
                              keep_pending=True)[0]["status"] == "awaiting_review"
    decision = {"reviewed_include": {"123": 0}, "reviewed_exclude": {}}
    assert review.materialize(rows, decision)[0]["status"] == "include"
    candidate["document_quote"] = "Выдуманная цитата"
    with pytest.raises(ValueError, match="quote/offset mismatch"):
        review.materialize(rows, decision)


def test_raw_span_handles_punctuation_and_linebreaks() -> None:
    text = "Пункт 2. Участник\nзакупки должен иметь лицензию."
    start, end = raw_span(text, "участник закупки должен иметь лицензию")
    assert text[start:end] == "Участник\nзакупки должен иметь лицензию"


def test_missing_notice_is_held_without_aborting_batch(tmp_path: Path) -> None:
    rows = prepare_rows(
        ["123"], {"123": {"procurement_id": "456"}},
        tmp_path / "fas", tmp_path / "notices",
    )
    assert rows == [{
        "complaint_number": "123", "procurement_id": "456",
        "status": "hold", "reason": "missing_notice_download", "candidates": [],
    }]
    materialized = review.materialize(rows, {"reviewed_include": {}, "reviewed_exclude": {}})
    assert materialized[0]["reason"] == "missing_notice_download"


def test_semantic_pair_inclusion_does_not_claim_an_exact_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(review, "ROOT", tmp_path)
    complaint = tmp_path / "data/raw/fas/123"
    notice = tmp_path / "data/raw/notices/456"
    (complaint / "text").mkdir(parents=True)
    (notice / "text").mkdir(parents=True)
    (complaint / "text/claim.txt").write_text(
        "В извещении установлено избыточное требование по 44-ФЗ.", encoding="utf-8"
    )
    (notice / "text/document.txt").write_text("Требование заказчика", encoding="utf-8")
    _meta(complaint, "files/claim.docx", "text/claim.txt")
    _meta(notice, "files/document.docx", "text/document.txt")
    rows = [{"complaint_number": "123", "procurement_id": "456", "candidates": []}]
    decisions = {
        "reviewed_include": {}, "reviewed_exclude": {},
        "reviewed_pair_include": {"123": "text/claim.txt"},
        "duplicate_groups": {"123": "same_template"},
    }
    result = review.materialize(rows, decisions)[0]
    assert result["status"] == "include_pair_only"
    assert result["case_group_id"] == "same_template"
    assert result["locator_status"] == "unverified"
    assert "condition" not in result
    assert result["annotation_level"] == "pair_only"

    decisions["reviewed_pair_include"]["123"] = "text/missing.txt"
    with pytest.raises(ValueError, match="not extracted"):
        review.materialize(rows, decisions)
    decisions["reviewed_pair_include"]["123"] = "text/claim.txt"
    decisions["reviewed_exclude"]["123"] = "conflicting"
    with pytest.raises(ValueError, match="conflicting"):
        review.materialize(rows, decisions)
