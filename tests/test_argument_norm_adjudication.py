"""Source checks for the conservative positive-label ledger."""

import hashlib

import pytest

from scripts import materialize_argument_norm_adjudication as materialize
from scripts.materialize_argument_norm_adjudication import adjudicate, expand_labels


def row(decision_path, *, verified=True):
    content = decision_path.read_text(encoding="utf-8")
    notice = decision_path.parent / "notice.txt"
    notice.write_text("Спорное условие", encoding="utf-8")
    complaint = decision_path.parent / "complaint.txt"
    complaint.write_text("Довод заявителя", encoding="utf-8")
    return {
        "complaint_number": "123", "procurement_id": "456", "case_group_id": "g",
        "complaint_argument": "Спорное условие", "complaint_argument_candidate": {},
        "complaint_source": str(complaint),
        "complaint_source_sha256": hashlib.sha256("Довод заявителя".encode()).hexdigest(),
        "notice_candidate": {
            "review_status": "verified_source_locator" if verified else "search_candidate_not_verified",
            "path": str(notice), "char_start": 0, "char_end": len("Спорное условие"),
            "quote": "Спорное условие",
            "source_sha256": hashlib.sha256("Спорное условие".encode()).hexdigest(),
        },
        "linked_decision_path": str(decision_path),
        "linked_decision_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "decision_present": True, "law_edition_applicability": "unverified_for_notice_date",
    }


def test_confirmed_label_requires_exact_fas_spans(tmp_path) -> None:
    decision = tmp_path / "decision.txt"
    decision.write_text("Довод подтверждён. Нарушен пункт 1 части 2 статьи 42.", encoding="utf-8")
    label = {"complaint_number": "123", "expected_count": 1, "status": "confirmed",
             "support_needle": "Довод подтверждён.",
             "norm_needle": "Нарушен пункт 1 части 2 статьи 42.",
             "norms": [{"law": "44-ФЗ", "article": "42", "part": "2", "point": "1"}]}
    result = adjudicate([row(decision)], [label])[0]
    assert result["status"] == "confirmed"
    assert result["fas_support"]["char_start"] == 0
    assert result["norms"][0]["point"] == "1"


def test_confirmed_label_rejects_unverified_notice(tmp_path) -> None:
    decision = tmp_path / "decision.txt"
    decision.write_text("Довод подтверждён. Нарушена статья 42.", encoding="utf-8")
    label = {"complaint_number": "123", "expected_count": 1, "status": "confirmed",
             "support_needle": "Довод подтверждён.", "norm_needle": "Нарушена статья 42.",
             "norms": [{"article": "42"}]}
    with pytest.raises(ValueError, match="verified notice locator"):
        adjudicate([row(decision, verified=False)], [label])


def test_confirmed_label_rejects_changed_notice(tmp_path) -> None:
    decision = tmp_path / "decision.txt"
    decision.write_text("Довод подтверждён. Нарушена статья 42.", encoding="utf-8")
    item = row(decision)
    (tmp_path / "notice.txt").write_text("Другое условие", encoding="utf-8")
    label = {"complaint_number": "123", "expected_count": 1, "status": "confirmed",
             "support_needle": "Довод подтверждён.", "norm_needle": "Нарушена статья 42.",
             "norms": [{"article": "42"}]}
    with pytest.raises(ValueError, match="notice source changed"):
        adjudicate([item], [label])


def test_manual_label_can_localize_argument_and_correct_notice(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(materialize, "ROOT", tmp_path)
    decision = tmp_path / "decision.txt"
    decision.write_text("Довод подтверждён. Нарушен пункт 1 части 2 статьи 42.", encoding="utf-8")
    item = row(decision, verified=False)
    item["complaint_argument"] = None
    notice_root = tmp_path / "data/raw/notices/456/text"
    notice_root.mkdir(parents=True)
    (notice_root / "notice_common.txt").write_text("Действительно спорное условие", encoding="utf-8")
    label = {"complaint_number": "123", "expected_count": 1, "status": "confirmed",
             "argument_needle": "Довод заявителя", "argument_summary": "Спор об условии",
             "notice_relative_path": "notice_common.txt",
             "notice_needle": "Действительно спорное условие",
             "support_needle": "Довод подтверждён.",
             "norm_needle": "Нарушен пункт 1 части 2 статьи 42.",
             "norms": [{"law": "44-ФЗ", "article": "42", "part": "2", "point": "1"}]}
    result = adjudicate([item], [label])[0]
    assert result["status"] == "confirmed"
    assert result["complaint_argument_source_span"]["quote"] == "Довод заявителя"
    assert result["notice_fragment"]["quote"] == "Действительно спорное условие"


def test_manual_label_can_replace_wrong_preselected_argument_and_notice(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(materialize, "ROOT", tmp_path)
    decision = tmp_path / "decision.txt"
    decision.write_text("Другой довод подтверждён. Нарушена статья 42.", encoding="utf-8")
    item = row(decision)
    complaint = tmp_path / "complaint.txt"
    complaint.write_text("Довод заявителя о другом условии", encoding="utf-8")
    item["complaint_source_sha256"] = hashlib.sha256(complaint.read_bytes()).hexdigest()
    notice_root = tmp_path / "data/raw/notices/456/text"
    notice_root.mkdir(parents=True)
    (notice_root / "correct.txt").write_text("Другое спорное условие", encoding="utf-8")
    label = {"complaint_number": "123", "expected_count": 1, "status": "confirmed",
             "argument_needle": "о другом условии", "argument_summary": "Другой довод",
             "notice_relative_path": "correct.txt", "notice_needle": "Другое спорное условие",
             "support_needle": "Другой довод подтверждён.",
             "norm_needle": "Нарушена статья 42.", "norms": [{"article": "42"}]}
    result = adjudicate([item], [label])[0]
    assert result["complaint_argument"] == "Другой довод"
    assert result["notice_fragment"]["quote"] == "Другое спорное условие"


def test_manual_label_can_attach_second_source_fragment(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(materialize, "ROOT", tmp_path)
    decision = tmp_path / "decision.txt"
    decision.write_text("Расхождение подтверждено. Нарушена статья 42.", encoding="utf-8")
    item = row(decision)
    notice_root = tmp_path / "data/raw/notices/456/text"
    notice_root.mkdir(parents=True)
    (notice_root / "second.txt").write_text("Второе условие", encoding="utf-8")
    label = {"complaint_number": "123", "expected_count": 1, "status": "confirmed",
             "support_needle": "Расхождение подтверждено.",
             "norm_needle": "Нарушена статья 42.", "norms": [{"article": "42"}],
             "notice_additional": [{"relative_path": "second.txt", "needle": "Второе условие"}]}
    result = adjudicate([item], [label])[0]
    assert result["notice_additional_fragments"][0]["quote"] == "Второе условие"


def test_missing_decision_never_positive(tmp_path) -> None:
    decision = tmp_path / "decision.txt"
    decision.write_text("", encoding="utf-8")
    item = row(decision)
    item["linked_decision_path"] = None
    item["decision_present"] = False
    assert adjudicate([item], [])[0]["status"] == "hold_no_linked_fas_decision"


def test_reviewed_hold_requires_exact_complaint_and_decision_evidence(tmp_path) -> None:
    decision = tmp_path / "decision.txt"
    decision.write_text("ФАС рассмотрела другой довод.", encoding="utf-8")
    item = row(decision, verified=False)
    label = {"complaint_number": "123", "expected_count": 1, "status": "hold",
             "review_reason_code": "claim_decision_ambiguity",
             "review_note": "Связь с выбранным доводом не установлена.",
             "argument_needle": "Довод заявителя",
             "decision_needle": "ФАС рассмотрела другой довод"}
    result = adjudicate([item], [label])[0]
    assert result["status"] == "hold_reviewed"
    assert result["review_reason_code"] == "claim_decision_ambiguity"
    with pytest.raises(ValueError, match="review evidence missing"):
        adjudicate([item], [dict(label, decision_needle="Несуществующий вывод")])


def test_review_group_count_guard(tmp_path) -> None:
    decision = tmp_path / "decision.txt"
    decision.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="group count changed"):
        expand_labels([{"case_group_id": "g", "expected_count": 2}], [row(decision)])
