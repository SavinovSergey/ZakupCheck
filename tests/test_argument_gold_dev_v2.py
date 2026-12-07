"""Claim-specific gold corrections must preserve the frozen split and provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scripts import build_argument_gold_dev_v2 as audit


P = "44FZ:2026-08-04:art."


def case(case_id: str, split: str, decision: Path) -> dict:
    old = P + "42:ch.1"
    label = {"law": "44-ФЗ", "article": "42", "part": "1", "point": None}
    return {
        "case_id": case_id, "split": split, "source_cohort": "new_positive",
        "provenance": {"decision_path": str(decision)},
        "target": {"gold_norms": [label], "gold_articles": ["42"]},
        "corpus_audit": {"gold_norm_resolution": [
            {"gold_norm": label, "norm_id": old, "status": "found"}],
            "gold_articles_found": True},
    }


def annotation(row: dict, decision: Path, root: Path, status: str, new: list[str]) -> dict:
    text = decision.read_text(encoding="utf-8")
    return {
        "case_id": row["case_id"], "status": status,
        "old_gold_norm_ids": audit.norm_ids(row), "new_gold_norm_ids": new,
        "decision_path": str(decision.relative_to(root)),
        "decision_sha256": hashlib.sha256(decision.read_bytes()).hexdigest(),
        "evidence_line_ranges": [[1, 2]],
        "decision_excerpts": ["".join(text.splitlines(keepends=True)[:2])],
        "reason": "checked selected argument",
    }


@pytest.mark.parametrize("exclude_status", sorted(audit.EXCLUDE_STATUSES))
def test_audit_updates_only_dev_and_excludes_non_upheld_argument(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exclude_status: str) -> None:
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    decision = tmp_path / "data/raw/fas/example/decision.txt"
    decision.parent.mkdir(parents=True)
    decision.write_text("selected claim\nlegal finding\n", encoding="utf-8")
    positive = case("positive", "dev", decision)
    rejected = case("rejected", "dev", decision)
    holdout = case("holdout", "holdout", decision)
    corrected = [P + "31:ch.6", P + "42:ch.2:p.1"]
    annotations = [annotation(positive, decision, tmp_path, "corrected", corrected),
                   annotation(rejected, decision, tmp_path, exclude_status, [])]
    output, meta = audit.build([positive, rejected, holdout], annotations,
                               {P + "42:ch.1", *corrected})
    assert [row["case_id"] for row in output] == ["positive"]
    assert output[0]["target"]["gold_articles"] == ["31", "42"]
    assert audit.norm_ids(output[0]) == corrected
    assert audit.norm_ids(positive) == [P + "42:ch.1"]
    assert meta["changed_cases"] == 1 and meta["excluded_cases"] == 1
    assert meta["excluded_ids"] == ["rejected"]
    with pytest.raises(ValueError, match="frozen dev gold"):
        audit.build([positive, holdout],
                    [annotation(holdout, decision, tmp_path, "corrected", corrected)],
                    {P + "42:ch.1", *corrected})


def test_audit_rejects_source_or_label_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    decision = tmp_path / "data/raw/fas/example/decision.txt"
    decision.parent.mkdir(parents=True)
    decision.write_text("selected claim\nlegal finding\n", encoding="utf-8")
    row = case("positive", "dev", decision)
    corrected = P + "42:ch.2:p.1"
    entry = annotation(row, decision, tmp_path, "corrected", [corrected])
    audit.validate_annotation(row, entry, {P + "42:ch.1", corrected})
    changed = {**entry, "old_gold_norm_ids": [P + "33:ch.1"]}
    with pytest.raises(ValueError, match="frozen dev gold"):
        audit.validate_annotation(row, changed, {P + "42:ch.1", corrected})
    decision.write_text("selected claim\nchanged finding\n", encoding="utf-8")
    with pytest.raises(ValueError, match="decision changed"):
        audit.validate_annotation(row, entry, {P + "42:ch.1", corrected})
    decision.write_text("selected claim\nlegal finding\n", encoding="utf-8")
    bad_norm = {**entry, "new_gold_norm_ids": [P + "42:ch.2:p.99"]}
    with pytest.raises(ValueError, match="invalid corrected gold"):
        audit.validate_annotation(row, bad_norm, {P + "42:ch.1", corrected})
