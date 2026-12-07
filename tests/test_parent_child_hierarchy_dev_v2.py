"""The second stage must preserve every candidate part and rank it without gold."""

from __future__ import annotations

import numpy as np
import pytest
from types import SimpleNamespace

from scripts.eval_parent_child_hierarchy_dev_v2 import (
    balance_articles, fuse_orders, local_child_orders, rank_parents, traverse_children,
)


def test_parent_fusion_keeps_all_candidates_and_is_deterministic() -> None:
    keys = ["44FZ:2026-08-04:art.33:ch.1", "44FZ:2026-08-04:art.42:ch.2",
            "44FZ:2026-08-04:art.42:ch.3"]
    # Each part wins one modality; equal RRF scores resolve by stable ID.
    orders = [keys, keys[1:] + keys[:1], keys[2:] + keys[:2]]
    result = fuse_orders(orders)
    assert result == keys
    assert set(result) == set(keys)
    with pytest.raises(ValueError, match="different candidate sets"):
        fuse_orders([keys, keys[:2]])


def test_full_part_score_and_article_balance_do_not_prune_parts() -> None:
    keys = ["44FZ:2026-08-04:art.33:ch.1", "44FZ:2026-08-04:art.33:ch.2",
            "44FZ:2026-08-04:art.42:ch.2"]
    index = {key: i for i, key in enumerate(keys)}
    rankings = rank_parents(set(keys), index,
                            np.array([3.0, 2.0, 1.0]),
                            np.array([1.0, 2.0, 3.0]),
                            np.array([2.0, 3.0, 1.0]))
    assert set(rankings["parent_full"]) == set(keys)
    assert set(rankings["parent_lexical"]) == set(keys)
    balanced = balance_articles(keys, ["art.33", "art.42"])
    assert balanced == [keys[0], keys[2], keys[1]]


def test_diagonal_traversal_keeps_deep_children_and_all_parents() -> None:
    assert traverse_children(["first", "second", "third"],
                             {"first": [10, 11], "second": [20], "third": [30]}) == [10, 11, 20, 30]
    with pytest.raises(ValueError, match="every candidate part"):
        traverse_children(["first"], {"first": [10], "second": [20]})


def test_child_rank_uses_parent_local_bm25_scores() -> None:
    calls = []
    def scores(tokens: list[str]) -> np.ndarray:
        calls.append(tokens)
        return np.array([0.0, 3.0, 2.0])
    index = SimpleNamespace(_bm25=SimpleNamespace(get_scores=scores))
    order = local_child_orders("спорный товар", np.array([0.0, 0.2, 0.3]),
                               {"part": [0, 1, 2]}, {"part": index})
    assert calls == [["спорный", "товар"]]
    assert order["part"] == [1, 2, 0]
