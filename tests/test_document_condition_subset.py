"""Offline checks for the separately curated document-condition subset."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_document_condition_subset.py"
SPEC = importlib.util.spec_from_file_location("build_document_condition_subset", SCRIPT)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    cases = tmp_path / "cases"
    docs = tmp_path / "notices"
    cases.mkdir()
    (docs / "p1/text").mkdir(parents=True)
    (docs / "p1/text/notice.txt").write_text("Title\nCondition A\nCondition B\n", encoding="utf-8")
    for split, case_id in [("dev", "case_d"), ("eval", "case_e")]:
        (cases / f"{case_id}.json").write_text(json.dumps({
            "case_id": case_id, "case_group_id": case_id, "split": split,
            "annotation_status": "verified", "edition_id": "edition", "procurement_id": "p1",
            "gold_norms": ["secret"], "outcome_evidence": "secret",
        }), encoding="utf-8")
    return cases, docs


def test_span_is_exact_and_includes_end_selector(tmp_path: Path) -> None:
    _, docs = _fixture(tmp_path)
    result = module.resolve_fragment({
        "fragment_id": "claim_1", "role": "claim", "path": "p1/text/notice.txt",
        "start": "Condition A", "end": "Condition B",
    }, docs, "p1")
    source = (docs / "p1/text/notice.txt").read_text(encoding="utf-8")
    assert result["quote"] == "Condition A\nCondition B"
    assert source[result["char_start"]:result["char_end"]] == result["quote"]


def test_selector_rejects_ambiguity_and_wrong_procurement(tmp_path: Path) -> None:
    _, docs = _fixture(tmp_path)
    spec = {"fragment_id": "claim_1", "role": "claim", "path": "p1/text/notice.txt",
            "anchor": "Condition"}
    with pytest.raises(ValueError, match="ambiguous"):
        module.resolve_fragment(spec, docs, "p1")
    with pytest.raises(ValueError, match="not inside procurement"):
        module.resolve_fragment({**spec, "occurrence": 0}, docs, "p2")


def test_all_verified_cases_need_explicit_decision_and_eval_gold_is_not_copied(
        tmp_path: Path) -> None:
    cases, docs = _fixture(tmp_path)
    review = {"include": ["case_d"], "hold": {"manual": ["case_e"]}, "exclude": {}}
    locators = [[{"case_id": "case_d", "fragments": [
        {"fragment_id": "claim_1", "role": "claim", "path": "p1/text/notice.txt",
         "anchor": "Condition A"}]}]]
    rows = module.build_rows(cases, docs, review, locators)
    assert [(row["split"], row["status"]) for row in rows] == [
        ("dev", "include"), ("eval", "hold")]
    assert all("gold_norms" not in row and "outcome_evidence" not in row for row in rows)
    with pytest.raises(ValueError, match="no review decision"):
        module.build_rows(cases, docs, {**review, "hold": {}}, locators)
