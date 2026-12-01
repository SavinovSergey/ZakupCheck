from __future__ import annotations

from scripts.eval_article_source_rrf_grid import (
    BASELINE, configurations, fuse_sources, name, source_category, summarize,
)


def test_fixed_grid_and_deterministic_ties() -> None:
    assert len(configurations()) == 12
    assert (30, 1, 1) in configurations()
    assert name(30, 1, 1) == BASELINE
    assert fuse_sources(["art.2", "art.1"], ["art.1", "art.2"],
                        k=30, dense_weight=1, bm25_weight=1) == ["art.1", "art.2"]


def test_weight_and_k_can_preserve_one_strong_source() -> None:
    dense = ["art.33", "art.2", "art.3", "art.4"]
    bm25 = ["art.4", "art.2", "art.3", "art.33"]
    balanced = fuse_sources(dense, bm25, k=30, dense_weight=1, bm25_weight=1)
    dense_heavy = fuse_sources(dense, bm25, k=30, dense_weight=2, bm25_weight=1)
    assert dense_heavy.index("art.33") < balanced.index("art.33")
    assert source_category("art.33", dense, bm25) == "both"
    assert source_category("art.5", dense, bm25) == "neither"


def test_source_categories() -> None:
    dense = [f"art.{i}" for i in range(1, 13)]
    bm25 = [f"art.{i}" for i in range(12, 0, -1)]
    assert source_category("art.1", dense, bm25) == "dense_only"
    assert source_category("art.12", dense, bm25) == "bm25_only"
    assert source_category("art.6", dense, bm25) == "both"


def test_selection_prefers_baseline_on_exact_metric_tie() -> None:
    rows = [{"case_id": "a", "case_group_id": "a", "gold_articles": ["1"]}]
    rank = ["art.1", "art.2"]
    rankings = {"a": {"dense": rank, "bm25": rank} |
                {name(*config): rank for config in configurations()}}
    assert summarize(rows, rankings)["winner"] == BASELINE
