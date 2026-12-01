from __future__ import annotations

from index.article_cards import article_rrf
from scripts.eval_article_rrf_cutoff_grid import POOL_SIZES, RRF_KS, evaluate_variant, fuse


def test_fuse_truncates_sources_before_rrf() -> None:
    dense = ["art.1", "art.2", "art.3"]
    bm25 = ["art.3", "art.2", "art.1"]
    assert fuse(dense, bm25, 1, 30) == ["art.1", "art.3"]
    assert fuse(dense, bm25, 2, 30)[0] == "art.2"
    assert fuse(dense, bm25, 3, 30) == article_rrf(
        [dense, bm25], weights=[1, 1], k=30, limit=10)


def test_grid_keeps_full_ranking_as_frozen_reference() -> None:
    dense = [f"art.{i}" for i in range(1, 85)]
    bm25 = list(reversed(dense))
    row = {"case_id": "case", "case_group_id": "group", "gold_articles": ["1"]}
    rankings = {"case:blind": {"verbatim_facet_dense": {
        "summary.dense": dense, "bm25": bm25,
    }}}
    result = evaluate_variant([row], rankings, "blind")
    frozen = result["grid"]["84"]["30"]
    assert POOL_SIZES[-1] == 84 and RRF_KS == tuple(range(5, 61, 5))
    assert frozen["identical_top10_to_frozen"] == 1
    assert frozen["vs_previous_n"]["gold_exited"] >= 0
    assert result["cases"]["case"]["top10"]["84"]["30"] == fuse(dense, bm25, 84, 30)
