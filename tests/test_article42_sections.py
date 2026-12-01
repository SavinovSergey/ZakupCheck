"""Offline checks for the article-42 section-card ablation."""

from __future__ import annotations

import pytest

from scripts.eval_article42_sections import adjusted_rankings, article42_group, baseline_rankings, force_article42_last, short_k_metrics, summarize, top3_error_analysis, unique_blind_query_hits


def test_adjusted_rankings_preserve_unique_articles() -> None:
    base = {
        "structural.bm25": ["art.31", "art.42", "art.33"],
        "summary.dense": ["art.31", "art.42", "art.33"],
        "bm25": ["art.31", "art.42", "art.33"],
    }
    updated = adjusted_rankings(base, ["art.42", "art.31", "art.33"], ["art.42", "art.33", "art.31"])
    assert updated["summary.dense"][0] == "art.42"
    assert updated["rrf_summary_dense_bm25"][0] == "art.42"
    assert all(len(rank) == len(set(rank)) for rank in updated.values())
    assert baseline_rankings(base)["rrf_summary_dense_bm25"][0] == "art.31"


def test_summary_counts_true_and_false_article42_promotions() -> None:
    rows = [
        {"case_id": "a", "case_group_id": "g1", "gold_articles": ["42"]},
        {"case_id": "b", "case_group_id": "g2", "gold_articles": ["31"]},
    ]
    methods = ("summary.dense", "bm25", "rrf_summary_dense_bm25")
    results = {
        "a:blind": {"old": {m: ["art.31", "art.42"] for m in methods},
                    "new": {m: ["art.42", "art.31"] for m in methods}},
        "b:blind": {"old": {m: ["art.31", "art.42"] for m in methods},
                    "new": {m: ["art.42", "art.31"] for m in methods}},
    }
    item = summarize(rows, results, "blind")
    assert item["n"] == 2
    assert item["methods"]["summary.dense"]["article42_gold_top10"] == [1, 1]
    assert item["methods"]["summary.dense"]["article42_non_gold_top10"] == [1, 1]
    assert item["methods"]["rrf_summary_dense_bm25"]["metrics"]["hit"]["old"] == 1.0


def test_short_k_metrics_use_the_requested_cutoff() -> None:
    rows = [
        {"case_id": "a", "gold_articles": ["42"]},
        {"case_id": "b", "gold_articles": ["31"]},
    ]
    results = {
        "a:blind": {"old": {"bm25": ["art.1", "art.2", "art.3", "art.42", "art.31", "art.4"]},
                    "new": {"bm25": ["art.1", "art.42", "art.2", "art.3", "art.31", "art.4"]}},
        "b:blind": {"old": {"bm25": ["art.1", "art.2", "art.3", "art.4", "art.42", "art.31"]},
                    "new": {"bm25": ["art.1", "art.2", "art.31", "art.3", "art.42", "art.4"]}},
    }
    metrics = short_k_metrics(rows, results, "blind", "bm25")
    assert metrics["3"]["hit_count"] == [0, 2]
    assert metrics["5"]["hit_count"] == [1, 2]
    assert metrics["3"]["recall"] == {"old": 0.0, "new": 1.0}
    assert metrics["5"]["ndcg"]["new"] > metrics["5"]["ndcg"]["old"]


def test_top3_error_analysis_uses_best_gold_rank_and_source_rescue() -> None:
    rows = [
        {"case_id": "a", "case_group_id": "g1", "gold_articles": ["42", "33"]},
        {"case_id": "b", "case_group_id": "g2", "gold_articles": ["7"]},
    ]
    results = {
        "a:blind": {
            "old": {"rrf_summary_dense_bm25": ["art.42", "art.1", "art.2", "art.33"]},
            "new": {"rrf_summary_dense_bm25": ["art.1", "art.2", "art.43", "art.33", "art.42"],
                    "summary.dense": ["art.33", "art.1", "art.2"],
                    "bm25": ["art.1", "art.2", "art.43", "art.33"]},
        },
        "b:blind": {
            "old": {"rrf_summary_dense_bm25": ["art.1", "art.2", "art.3", "art.7"]},
            "new": {"rrf_summary_dense_bm25": ["art.1", "art.2", "art.3", "art.7"],
                    "summary.dense": ["art.1", "art.2", "art.3", "art.7"],
                    "bm25": ["art.1", "art.2", "art.3", "art.7"]},
        },
    }
    analysis = top3_error_analysis(rows, results)
    assert analysis["hit3"] == 0
    assert analysis["counts"]["miss"] == 2
    assert analysis["counts"]["4–5"] == 2
    assert analysis["source_rescue"] == {"10": 1, "00": 1}
    assert analysis["false_top"]["art.43"] == 1
    assert analysis["removal_rescue"]["art.43"] == 1
    assert analysis["loss_groups"] == 1


def test_gold_group_normalizes_old_locator_and_forced_control() -> None:
    assert article42_group(["ch.2:p.1"]) == "ch.2.p.1"
    assert article42_group(["ch.1:p.12"]) == "ch.1.p.12"
    assert article42_group(["ch.2"]) == "other"
    assert force_article42_last(["art.42", "art.31", "art.33"]) == ["art.31", "art.33", "art.42"]


def test_identical_blind_queries_must_have_identical_gold() -> None:
    rows = [
        {"case_id": "a", "blind_query": "same", "gold_articles": ["42"]},
        {"case_id": "b", "blind_query": "same", "gold_articles": ["31"]},
    ]
    with pytest.raises(ValueError, match="different gold"):
        unique_blind_query_hits(rows, {})
