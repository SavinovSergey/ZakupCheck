"""Structural routing and depth allocation in the dev-only hierarchy search."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.eval_hierarchical_chunks_dev import (
    fulltext_parent_order, hierarchical_order, parent_id,
)


def test_parent_id_maps_point_to_part_and_rejects_cross_part_chunk() -> None:
    units = {
        "article": SimpleNamespace(level="article", norm_id="article", parent_norm_id=None),
        "part1": SimpleNamespace(level="part", norm_id="part1", parent_norm_id="article"),
        "part2": SimpleNamespace(level="part", norm_id="part2", parent_norm_id="article"),
        "point1": SimpleNamespace(level="point", norm_id="point1", parent_norm_id="part1"),
    }
    assert parent_id(SimpleNamespace(chunk_id="a", norm_ids=["part1", "point1"]), units) == "part1"
    assert parent_id(SimpleNamespace(chunk_id="b", norm_ids=["point1"]), units) == "part1"
    with pytest.raises(ValueError, match="crosses parent parts"):
        parent_id(SimpleNamespace(chunk_id="c", norm_ids=["part2", "point1"]), units)


def test_hierarchy_traverses_siblings_at_increasing_depth() -> None:
    order, parents = hierarchical_order(
        [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5],
        ["part1"] * 4 + ["part2"] * 2, parent_cap=2,
    )
    assert parents == ["part1", "part2"]
    assert order == [0, 1, 4, 2, 5, 3]
    limited, _ = hierarchical_order(
        [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5],
        ["part1"] * 4 + ["part2"] * 2, parent_cap=1,
    )
    assert limited == [0, 1, 2, 3]


def test_fulltext_parent_order_uses_only_selected_articles() -> None:
    order = fulltext_parent_order(
        np.array([0.0, 99.0, 2.0]), np.array([3.0, 99.0, 1.0]),
        {"part1", "part3"}, {"part1": 0, "part2": 1, "part3": 2},
    )
    assert order == ["part1", "part3"]
