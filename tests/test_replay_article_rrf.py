"""Offline checks for the text-free article retrieval result snapshot."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts.replay_article_rrf import DEFAULT_SNAPSHOT, matches_expected_summary, metrics, summarize


def test_binary_article_metrics() -> None:
    hit, recall, ndcg, all_hit = metrics(["7", "42"], ["art.42", "art.33", "art.7"], 3)
    assert (hit, recall, all_hit) == (1.0, 1.0, 1.0)
    assert 0 < ndcg < 1
    assert metrics(["7", "42"], ["art.42", "art.33", "art.7"], 1)[1] == 0.5


def test_frozen_dev_snapshot_matches_report() -> None:
    snapshot = json.loads(DEFAULT_SNAPSHOT.read_text(encoding="utf-8"))
    result = summarize(snapshot)
    assert matches_expected_summary(result, snapshot["expected"])
    assert result["cases"] == 139
    assert result["groups"] == 128
    best = result["variants"]["blind"]["rrf_summary_dense_bm25"]["10"]
    assert best["hit_count"] == 132
    assert best["all_hit_count"] == 120
    assert round(best["recall"], 3) == 0.910
    assert round(best["ndcg"], 3) == 0.568


def test_frozen_summary_rejects_metric_drift() -> None:
    snapshot = json.loads(DEFAULT_SNAPSHOT.read_text(encoding="utf-8"))
    result = summarize(snapshot)
    expected = copy.deepcopy(snapshot["expected"])
    best = expected["variants"]["blind"]["rrf_summary_dense_bm25"]["10"]
    original_recall = best["recall"]
    best["recall"] = original_recall + 1e-14
    assert matches_expected_summary(result, expected)
    best["recall"] = original_recall + 1e-6
    assert not matches_expected_summary(result, expected)
    best["recall"] = original_recall
    best["hit_count"] += 1
    assert not matches_expected_summary(result, expected)


def test_snapshot_contains_no_case_text_or_holdout() -> None:
    snapshot = json.loads(DEFAULT_SNAPSHOT.read_text(encoding="utf-8"))
    assert snapshot["split"] == "dev"
    assert set(snapshot) == {"schema_version", "split", "stage", "description", "provenance", "cases", "expected"}
    for row in snapshot["cases"]:
        assert set(row) == {"id", "group", "gold", "blind", "raw"}
        assert row["id"].startswith("dev_")
        assert row["group"].startswith("group_")
        assert all(value.isdigit() or value.replace(".", "").isdigit() for value in row["gold"])
        for variant in ("blind", "raw"):
            assert all(article.startswith("art.") for ranking in row[variant].values() for article in ranking)


def test_duplicate_ranking_is_rejected() -> None:
    snapshot = json.loads(DEFAULT_SNAPSHOT.read_text(encoding="utf-8"))
    changed = copy.deepcopy(snapshot)
    ranking = changed["cases"][0]["blind"]["summary.dense"]
    ranking[1] = ranking[0]
    with pytest.raises(ValueError, match="invalid gold"):
        summarize(changed)


def test_missing_case_is_rejected() -> None:
    snapshot = json.loads(DEFAULT_SNAPSHOT.read_text(encoding="utf-8"))
    snapshot["cases"].pop()
    with pytest.raises(ValueError, match="139"):
        summarize(snapshot)
