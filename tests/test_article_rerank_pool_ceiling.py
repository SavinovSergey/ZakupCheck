"""Offline checks for article candidate-pool oracle bounds."""

from __future__ import annotations

import pytest

from scripts.analyze_article_rerank_pool_ceiling import METHOD, STAGE, analyze, oracle_order


def test_oracle_order_keeps_only_pool_articles_and_is_unique() -> None:
    assert oracle_order(["art.3", "art.1", "art.2"], ["2", "4"]) == ["art.2", "art.3", "art.1"]
    with pytest.raises(ValueError, match="unique"):
        oracle_order(["art.2", "art.2"], ["2"])


def test_pool_ceiling_recovers_at_15_and_20_without_gold_leakage() -> None:
    ranking = [f"art.{i}" for i in range(1, 85)]
    rows = [
        {"case_id": "a", "case_group_id": "a", "gold_articles": ["12", "40"]},
        {"case_id": "b", "case_group_id": "b", "gold_articles": ["19"]},
        {"case_id": "c", "case_group_id": "c", "gold_articles": ["30"]},
    ]
    rankings = {f"{row['case_id']}:blind": {STAGE: {METHOD: ranking}} for row in rows}
    result = analyze(rows, rankings)
    assert result["observed"]["10"]["hit_count"] == 0
    assert result["thresholds"]["10"]["oracle_final"]["10"]["hit_count"] == 0
    assert result["thresholds"]["15"]["oracle_final"]["10"]["hit_count"] == 1
    assert result["thresholds"]["20"]["oracle_final"]["10"]["hit_count"] == 2
    assert result["thresholds"]["15"]["new_hit_vs_top10"] == ["a"]
    assert result["thresholds"]["20"]["new_hit_vs_previous_pool"] == ["b"]
    assert result["thresholds"]["20"]["pool_gold_count"] == 2
    assert result["thresholds"]["20"]["oracle_final"]["10"]["recall"] == pytest.approx(0.5)


def test_pool_rejects_incomplete_or_duplicate_article_ranking() -> None:
    rows = [{"case_id": "a", "case_group_id": "a", "gold_articles": ["1"]}]
    with pytest.raises(ValueError, match="84-article"):
        analyze(rows, {"a:blind": {STAGE: {METHOD: ["art.1", "art.1"]}}})
