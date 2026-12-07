from types import SimpleNamespace

import numpy as np
import pytest

from scripts.eval_norm_candidate_pools_v7 import norm_scores, pools, select


def test_each_norm_can_use_different_best_windows_without_window_count_votes():
    chunks = [SimpleNamespace(norm_ids=[nid]) for nid in ("a", "a", "b")]
    dense = np.array([.1, .9, .8])
    lexical = np.array([9., .1, 8.])
    reps = {"a": 0, "b": 2}
    scores, channels = norm_scores(chunks, [0, 1, 2], dense, lexical, reps)
    assert channels == [[0, 2], [0, 2]]
    assert scores[0] == pytest.approx(2 / 31)
    assert scores[2] == pytest.approx(2 / 32)
    chunks.append(SimpleNamespace(norm_ids=["a"]))
    more_scores, more_channels = norm_scores(
        chunks, [0, 1, 2, 3], np.append(dense, .9), np.append(lexical, .1), reps)
    assert scores == more_scores and channels == more_channels


def test_multi_norm_quote_uses_max_score_and_is_returned_once():
    chunks = [SimpleNamespace(norm_ids=["a", "b"]), SimpleNamespace(norm_ids=["c"])]
    scores, channels = norm_scores(chunks, [0, 1], np.array([4., 3.]),
                                  np.array([4., 3.]), {"a": 0, "b": 0, "c": 1})
    assert scores[0] == pytest.approx(2 / 31)
    assert channels == [[0, 1], [0, 1]]


def test_fragment_proposals_do_not_vote_or_change_full_query_scores():
    order = list(range(100))
    channels = [order, list(reversed(order))]
    fragments = [list(range(45, 50))]
    one = pools(order, channels, fragments)
    many = pools(order, channels, fragments * 20)
    assert one == many
    scores = {i: 1 / (30 + i + 1) for i in order}
    original = dict(scores)
    costs = {i: 100 for i in order}
    assert select(one["fragments"], scores, costs) == select(one["base"], scores, costs)
    assert scores == original


def test_controls_match_unique_pool_size_per_case_without_forcing_candidates():
    order = list(range(100))
    result = pools(order, [list(reversed(order)), order], [list(range(60, 65))])
    assert len(result["union"]) == 60 and len(result["combined"]) == 65
    for name in ("union", "fragments", "combined"):
        assert len(result[name]) == len(set(result[name])) == len(result[name + "_depth"])
        assert result[name + "_depth"] == order[:len(result[name])]
        assert set(result["base"]) <= set(result[name])
