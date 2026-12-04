import hashlib

import pytest

from scripts import materialize_simple_article_review as review


def test_article_ids_keep_only_44_fz():
    assert review.article_ids([
        {"law": "44-ФЗ", "article": "42"},
        {"law": "ПП РФ № 2571", "article": "18"},
        {"law": "44-ФЗ", "article": "31"},
        {"law": "44-ФЗ", "article": "42"},
    ]) == ["31", "42"]


def test_explicit_norm_locator_is_extracted_without_guessing_point():
    quote = "нарушение пункта 12 части 1 статьи 42 и части 4 статьи 31"
    assert review.direct_norms_from_fas_quote(quote, ["31", "42"]) == [
        {"law": "44-ФЗ", "article": "42", "part": "1", "point": "12"},
        {"law": "44-ФЗ", "article": "31", "part": "4", "point": None},
    ]
    assert review.direct_norms_from_fas_quote("нарушившим требования 33, 42 статей", ["33", "42"]) == []


def test_subpoint_gold_uses_addressable_parent_without_changing_citation():
    cited = [{"law": "44-ФЗ", "article": "14", "part": "2", "point": "1(б)"}]
    assert review.corpus_gold_norms(cited) == [
        {"law": "44-ФЗ", "article": "14", "part": "2", "point": "1"}
    ]
    assert cited[0]["point"] == "1(б)"


def test_ready_condition_is_not_a_legal_label(monkeypatch, tmp_path):
    decision = tmp_path / "decision.txt"
    decision.write_text("ФАС признала нарушение статьи 33", encoding="utf-8")
    monkeypatch.setattr(review, "linked_decision", lambda *_: (decision, decision.read_text()))
    first = [{"complaint_number": "one", "procurement_id": "p", "case_group_id": "p",
              "status": "ready", "complaint_argument": "Довод", "fragment": {"quote": "Условие"}}]
    rows = review.build_rows(first, [], [], [], [])
    assert rows[0]["article_status"] == "needs_claim_specific_fas_review"
    assert rows[0]["gold_articles"] == []


def test_first_batch_override_needs_exact_fas_evidence(monkeypatch, tmp_path):
    decision = tmp_path / "decision.txt"
    decision.write_text("ФАС признала нарушение статьи 33", encoding="utf-8")
    complaint = tmp_path / "complaint.txt"
    complaint.write_text("Довод участника", encoding="utf-8")
    monkeypatch.setattr(review, "linked_decision", lambda *_: (decision, decision.read_text()))
    first = [{"complaint_number": "one", "procurement_id": "p", "case_group_id": "p",
              "status": "ready", "complaint_argument": "Довод", "fragment": None,
              "argument_provenance": {
                  "path": str(complaint), "source_sha256": hashlib.sha256(complaint.read_bytes()).hexdigest(),
                  "anchor_char_start": 0, "anchor_char_end": 5, "anchor_quote": "Довод",
              }}]
    label = {"complaint_number": "one", "gold_articles": ["33"],
             "fas_article_quote": "нарушение статьи 33", "note": "Подтверждено"}
    assert review.build_rows(first, [], [], [], [label])[0]["article_status"] == "confirmed_article"
    with pytest.raises(ValueError, match="FAS evidence absent"):
        review.build_rows(first, [], [], [], [dict(label, fas_article_quote="статья 42")])
    rejected = {"complaint_number": "one", "status": "rejected",
                "decision_rejection_quote": "ФАС признала", "note": "Другой довод"}
    row = review.build_rows(first, [], [], [], [rejected])[0]
    assert row["article_status"] == "fas_rejected_selected_argument"
    assert row["gold_articles"] == []


def test_duplicate_complaints_are_rejected(monkeypatch):
    monkeypatch.setattr(review, "linked_decision", lambda *_: (None, None))
    first = [{"complaint_number": "one", "procurement_id": "p", "status": "hold"}]
    prefilter = [{"complaint_number": "one", "procurement_id": "p", "status": "exclude"}]
    with pytest.raises(ValueError, match="duplicate complaint"):
        review.build_rows(first, prefilter, [], [], [])
