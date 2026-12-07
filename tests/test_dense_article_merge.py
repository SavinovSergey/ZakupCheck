"""Article-aware dense scheduling stays deterministic and within candidate depth."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.eval_dense_article_merge import article_dense_rankings, merge_by_article_rank


def test_local_dense_rankings_do_not_reorder_articles() -> None:
    scores = np.array([0.3, 0.9, 0.5, 0.8], dtype=np.float32)
    local = article_dense_rankings(scores, ["art.1", "art.2"], {"art.1": [0, 2], "art.2": [1, 3]})
    assert local == {"art.1": [2, 0], "art.2": [1, 3]}


def test_rank_product_respects_depth_and_article_priority_on_ties() -> None:
    local = {"art.1": [0, 1, 2, 3], "art.2": [4, 5, 6, 7]}
    assert merge_by_article_rank(local, ["art.1", "art.2"], depth=2, power=1) == [0, 1, 4, 5]
    assert merge_by_article_rank(local, ["art.1", "art.2"], depth=3, power=2) == [0, 1, 2, 4, 5, 6]


def test_rejects_duplicate_chunks_and_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        merge_by_article_rank({"art.1": [0], "art.2": [0]}, ["art.1", "art.2"], depth=10, power=1)
    with pytest.raises(ValueError):
        merge_by_article_rank({"art.1": [0]}, ["art.1"], depth=0, power=1)
    with pytest.raises(ValueError):
        merge_by_article_rank({"art.1": [0]}, ["art.1"], depth=1, power=3)
