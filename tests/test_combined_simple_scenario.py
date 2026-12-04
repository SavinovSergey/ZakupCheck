import hashlib
import json

import pytest

from scripts import build_combined_simple_scenario as combined


def test_promoted_groups_are_deterministic_and_whole():
    rows = [
        {"case_group_id": "a", "split": "dev"},
        {"case_group_id": "a", "split": "dev"},
        {"case_group_id": "b", "split": "dev"},
        {"case_group_id": "c", "split": "dev"},
        {"case_group_id": "d", "split": "holdout"},
    ]
    selected = combined.promoted_groups(rows, 2)
    assert selected == combined.promoted_groups(rows, 2)
    assert sum(sum(row["case_group_id"] == group for row in rows) for group in selected) == 2
    assert "d" not in selected
    with pytest.raises(ValueError, match="cannot select"):
        combined.promoted_groups(rows, 5)


def test_new_case_requires_addressable_gold_norm():
    row = {"case_id": "new", "target": {"gold_norms": [{"article": "96", "part": "8.1"}]},
           "corpus_audit": {"gold_norm_resolution": [
               {"status": "found", "norm_id": "44FZ:ed:art.96:ch.8.1"}]}}
    combined.validate_new_gold(row, {"44FZ:ed:art.96:ch.8.1"})
    row["corpus_audit"]["gold_norm_resolution"][0]["status"] = "not_found_in_corpus"
    with pytest.raises(ValueError, match="lacks addressable gold norm"):
        combined.validate_new_gold(row, {"44FZ:ed:art.96:ch.8.1"})
    row["target"]["gold_norms"] = []
    row["corpus_audit"]["gold_norm_resolution"] = []
    with pytest.raises(ValueError, match="lacks addressable gold norm"):
        combined.validate_new_gold(row, set())


def test_old_case_is_converted_to_gold_free_request(tmp_path):
    cases = tmp_path / "cases"
    cases.mkdir()
    notices = tmp_path / "notices"
    claim = notices / "p" / "text" / "claim.txt"
    claim.parent.mkdir(parents=True)
    quote = "Достаточно длинное оспариваемое условие закупки"
    claim.write_text(quote, encoding="utf-8")
    case = {
        "case_id": "old", "annotation_status": "verified", "outcome": "upheld",
        "split": "dev", "case_group_id": "p", "procurement_id": "p",
        "edition_id": "2026-08-04", "notice_date": "2026-09-01",
        "complaint_argument_blind": "Спорное условие", "gold_norms": ["44FZ:2026-08-04:art.33:ch.1"],
    }
    (cases / "old.json").write_text(json.dumps(case), encoding="utf-8")
    item = {
        "case_id": "old", "status": "include", "split": "dev",
        "case_group_id": "p", "procurement_id": "p", "edition_id": "2026-08-04",
        "fragments": [{
            "fragment_id": "claim", "role": "claim", "path": str(claim),
            "char_start": 0, "char_end": len(quote), "quote": quote,
            "source_sha256": hashlib.sha256(claim.read_bytes()).hexdigest(),
        }],
    }
    row = combined.old_case_row(item, cases, notices, set(case["gold_norms"]))
    assert row["pipeline_request"]["fragments"][0]["path"] == "p/text/claim.txt"
    assert "gold_norms" not in row["pipeline_request"]
    assert row["target"]["gold_articles"] == ["33"]
    case["notice_date"] = "2026-07-01"
    (cases / "old.json").write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(ValueError, match="precedes selected edition"):
        combined.old_case_row(item, cases, notices, set(case["gold_norms"]))
