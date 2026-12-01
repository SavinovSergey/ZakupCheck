"""Offline guards for the one-shot frozen article holdout run."""

from __future__ import annotations

import json

import pytest

from scripts.report_frozen_article_holdout import build_report
from scripts.replay_article_rrf import DEFAULT_SNAPSHOT
from scripts.run_frozen_article_rrf import load_queries
from scripts.run_frozen_article_rrf import EXPECTED_CARDS, EXPECTED_CORPUS


def _rows() -> list[dict]:
    rows = []
    for split, count, groups in (("dev", 139, 128), ("holdout", 50, 49)):
        for index in range(count):
            rows.append({
                "case_id": f"{split}_{index:03d}",
                "case_group_id": f"{split}_group_{index % groups:03d}",
                "split": split,
                "gold_articles": ["42"],
                "blind_query": "довод и условие",
                "raw_query": "довод и условие со статьёй 42",
            })
    return rows


def _write(tmp_path, rows: list[dict]):
    path = tmp_path / "queries.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def test_holdout_selection_does_not_mix_dev(tmp_path) -> None:
    selected = load_queries(_write(tmp_path, _rows()), None, split="holdout")
    assert len(selected) == 50
    assert len({row["case_group_id"] for row in selected}) == 49
    assert {row["split"] for row in selected} == {"holdout"}


def test_changed_holdout_split_is_rejected(tmp_path) -> None:
    rows = _rows()
    rows[-1]["case_group_id"] = rows[0]["case_group_id"]
    with pytest.raises(ValueError, match="groups overlap"):
        load_queries(_write(tmp_path, rows), None, split="holdout")


def test_incomplete_query_file_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="189-case"):
        load_queries(_write(tmp_path, _rows()[:-1]), None, split="holdout")


def test_aggregate_holdout_report_contains_no_case_ids() -> None:
    cases = []
    ranking = [f"art.{index}" for index in range(1, 11)]
    for index in range(50):
        cases.append({
            "case_id": f"private_{index}",
            "case_group_id": f"group_{index % 49}",
            "gold_articles": ["1"],
            "rankings": {variant: {method: ranking for method in
                                   ("summary.dense", "bm25", "rrf_summary_dense_bm25")}
                         for variant in ("blind", "raw")},
            "latency_ms": {"blind": 10.0, "raw": 11.0},
        })
    trace = {"split": "holdout", "partial": False, "corpus_sha256": EXPECTED_CORPUS,
             "cards_sha256": EXPECTED_CARDS, "card_build_s": 1.0, "cases": cases}
    dev = json.loads(DEFAULT_SNAPSHOT.read_text(encoding="utf-8"))
    report = build_report(trace, dev)
    assert "50/50" in report
    assert "private_" not in report
    trace["partial"] = True
    with pytest.raises(ValueError, match="complete holdout"):
        build_report(trace, dev)
