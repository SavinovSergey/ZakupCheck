import hashlib
import json

import pytest

from scripts.build_simple_article_dataset import (
    add_corpus_audit, build_dataset, build_manifest, split_for_group,
)


def row(case_id, group, fragment=None, status="confirmed_article"):
    return {
        "article_status": status,
        "complaint_number": case_id,
        "case_group_id": group,
        "procurement_id": group,
        "complaint_argument": "Довод участника",
        "linked_decision_path": "decision.txt",
        "complaint_source": "complaint.txt",
        "source_batch": "batch1",
        "gold_articles": ["33"],
        "gold_norms": [{"article": "33", "part": "1", "point": None}],
        "notice_fragment": fragment,
    }


def test_group_split_is_stable_and_same_for_multiple_complaints(tmp_path):
    rows = build_dataset([row("b", "p"), row("a", "p"), row("c", "q")], tmp_path)
    assert [item["case_id"] for item in rows] == ["a", "b", "c"]
    assert rows[0]["split"] == rows[1]["split"] == split_for_group("p")
    assert len({item["case_group_id"] for item in rows}) == 2


def test_only_verified_notice_locator_is_model_input(tmp_path):
    path = tmp_path / "notice.txt"
    path.write_text("Условие закупки", encoding="utf-8")
    fragment = {
        "path": "notice.txt", "char_start": 0, "char_end": 7,
        "quote": "Условие", "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    verified, candidate, absent = build_dataset([
        row("a", "p", fragment),
        row("b", "q", dict(fragment, review_status="search_candidate_not_verified")),
        row("c", "r"),
    ], tmp_path)
    assert [x["fragment_status"] for x in (verified, candidate, absent)] == [
        "verified_locator", "candidate_only", "absent",
    ]
    assert verified["input"]["notice_fragment"] == {
        **fragment, "fragment_id": "claim_1", "role": "claim",
    }
    assert candidate["input"]["notice_fragment"] is None
    assert absent["input"]["notice_fragment"] is None


def test_changed_source_and_duplicate_complaint_fail(tmp_path):
    path = tmp_path / "notice.txt"
    path.write_text("Условие", encoding="utf-8")
    fragment = {
        "path": "notice.txt", "char_start": 0, "char_end": 7,
        "quote": "Условие", "source_sha256": "bad",
    }
    with pytest.raises(ValueError, match="hash changed"):
        build_dataset([row("a", "p", fragment)], tmp_path)
    with pytest.raises(ValueError, match="duplicate complaint"):
        build_dataset([row("a", "p"), row("a", "p")], tmp_path)


def test_unconfirmed_rows_are_excluded(tmp_path):
    assert build_dataset([row("a", "p", status="needs_claim_specific_fas_review")], tmp_path) == []


def test_confirmed_row_requires_gold_norm(tmp_path):
    source = row("a", "p")
    source["gold_norms"] = []
    with pytest.raises(ValueError, match="incomplete confirmed row"):
        build_dataset([source], tmp_path)


def test_corpus_audit_builds_only_compatible_requests(tmp_path):
    notices = tmp_path / "notices"
    edition_dir = tmp_path / "law"
    edition_dir.mkdir()
    (edition_dir / "edition.json").write_text(json.dumps({
        "edition_id": "2026-08-04", "effective_from": "2026-08-04", "content_sha256": "lawhash",
    }))
    (edition_dir / "norm_units.jsonl").write_text(json.dumps({
        "article": "33", "part": None, "point": None,
        "norm_id": "44FZ:2026-08-04:art.33", "is_repealed": False,
    }) + "\n")
    rows = []
    for case_id, date in [("a", "05.08.2026"), ("b", "03.08.2026")]:
        folder = notices / case_id / "text"
        folder.mkdir(parents=True)
        (folder / "notice_common.txt").write_text(f"Размещено\n{date}\n", encoding="utf-8")
        source = folder / "claim.txt"
        quote = "Достаточно длинное условие закупки"
        source.write_text(quote, encoding="utf-8")
        rows.append(row(case_id, case_id, {
            "path": str(source), "char_start": 0, "char_end": len(quote),
            "quote": quote, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }))
    dataset = build_dataset(rows, notices)
    add_corpus_audit(dataset, notices, edition_dir)
    assert dataset[0]["pipeline_request"]["fragments"][0]["path"] == "a/text/claim.txt"
    assert dataset[1]["pipeline_request"] is None
    assert dataset[1]["corpus_audit"]["date_status"] == "before_corpus_effective_from"
    assert dataset[0]["corpus_audit"]["gold_norm_resolution"][0]["status"] == "not_found_in_corpus"
    assert build_manifest(dataset, "hash")["pipeline_requests"] == 1


def test_additional_verified_fragment_is_context(tmp_path):
    path = tmp_path / "notice.txt"
    quote = "Проверенное условие и дополнительный контекст"
    path.write_text(quote, encoding="utf-8")
    fragment = {
        "path": str(path), "char_start": 0, "char_end": len(quote),
        "quote": quote, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    source = row("a", "p", fragment)
    source["notice_additional_fragments"] = [fragment]
    result = build_dataset([source], tmp_path)[0]
    assert result["input"]["notice_context_fragments"][0]["role"] == "context"
    assert result["input"]["notice_context_fragments"][0]["fragment_id"] == "context_1"
