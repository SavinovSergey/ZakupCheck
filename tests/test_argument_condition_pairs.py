import hashlib

import pytest

from scripts import materialize_argument_condition_pairs as module


def _row(status="include_pair_only"):
    return {
        "complaint_number": "123",
        "procurement_id": "456",
        "case_group_id": "group",
        "split": "new_unassigned_pool",
        "status": status,
        "reason": "old_reason",
    }


def test_pair_only_is_not_promoted_without_document_locator():
    assert module.materialize([_row()], {})[0]["status"] == "awaiting_document_locator"
    with pytest.raises(ValueError, match="no verified document locator"):
        module.materialize([_row()], {"123": {"status": "ready", "complaint_argument": "argument"}})


def test_pending_review_is_not_treated_as_a_negative_case():
    result = module.materialize([_row("awaiting_review")], {})[0]
    assert result["status"] == "awaiting_review"
    assert result["reason"] == "old_reason"


def test_hold_overrides_old_lexical_include():
    result = module.materialize([_row("include")], {
        "123": {"status": "hold", "reason": "absence_not_quotable"}
    })[0]
    assert result["status"] == "hold"
    assert "fragment" not in result


def test_ready_has_verified_source_spans(tmp_path, monkeypatch):
    complaint = tmp_path / "complaint.txt"
    document = tmp_path / "notice.txt"
    complaint.write_text("prefix disputed requirement and objection", encoding="utf-8")
    document.write_text("disputed requirement", encoding="utf-8")
    monkeypatch.setattr(module, "validate_candidate", lambda *_: None)
    row = _row("include")
    row["condition"] = {
        "complaint_path": str(complaint),
        "claim_char_start": 7,
        "claim_char_end": 27,
        "document_path": str(document),
        "document_char_start": 0,
        "document_char_end": 20,
        "document_quote": "disputed requirement",
        "document_sha256": hashlib.sha256(document.read_bytes()).hexdigest(),
    }
    result = module.materialize([row], {
        "123": {"status": "ready", "complaint_argument": "The requirement is disputed."}
    })[0]
    assert result["status"] == "ready"
    assert result["argument_provenance"]["anchor_quote"] == "disputed requirement"
    assert result["fragment"]["quote"] == document.read_text(encoding="utf-8")


def test_unknown_or_conflicting_review_fails():
    with pytest.raises(ValueError, match="unknown pair"):
        module.materialize([_row()], {"other": {"status": "hold", "reason": "x"}})
    with pytest.raises(ValueError, match="excluded/held"):
        module.materialize([_row("exclude")], {
            "123": {"status": "ready", "complaint_argument": "x"}
        })


def test_manual_locator_requires_unique_anchors_in_original_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    complaint_root = tmp_path / "data/raw/fas/123"
    notice_root = tmp_path / "data/raw/notices/456"
    complaint_root.mkdir(parents=True)
    (notice_root / "text").mkdir(parents=True)
    complaint = complaint_root / "complaint.txt"
    complaint.write_text("A specific objection to clause X.", encoding="utf-8")
    (notice_root / "text/doc.txt").write_text("Clause X is mandatory.", encoding="utf-8")
    (notice_root / "meta.json").write_text(
        '{"extracted":[{"source":"files/doc.txt","text_path":"text/doc.txt"}]}',
        encoding="utf-8",
    )
    row = _row()
    row["complaint_path"] = str(complaint)
    review = {"123": {
        "status": "ready", "complaint_argument": "Clause X is disputed.",
        "argument_anchor": "specific objection",
        "document_selector": {"path": "text/doc.txt", "start": "Clause X is mandatory."},
    }}
    result = module.materialize([row], review)[0]
    assert result["status"] == "ready"
    assert result["fragment"]["quote"] == "Clause X is mandatory."
    review["123"]["document_selector"]["start"] = "not there"
    with pytest.raises(ValueError, match="notice start"):
        module.materialize([row], review)
