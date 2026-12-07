"""Fragment rank aggregation and gold-free context diversification."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import eval_norm_fragment_diversity_v10 as study


def test_fragment_vote_uses_best_window_of_norm():
    chunks = [SimpleNamespace(norm_ids=["a"]), SimpleNamespace(norm_ids=["a"]),
              SimpleNamespace(norm_ids=["b"])]
    dense = np.array([[.1], [.9], [.8]])
    vote = study.fragment_quote_votes(chunks, [0, 1, 2], {"a": 0, "b": 2}, dense)
    assert vote[0] == pytest.approx(1 / 31)
    assert vote[2] == pytest.approx(1 / 32)


def test_proposals_exclude_current_and_nonpositive():
    assert study.proposals([0], {0: .9, 1: .4, 2: 0.}, 3) == [1]


def test_diversity_changes_order_and_obeys_budget():
    terms = {0: {"object"}, 1: {"object"}, 2: {"price"}}
    order = study.diversify([0, 1, 2], {0: 1., 1: .95, 2: .9},
                            {0: 1, 1: 1, 2: 1}, terms, .3)
    assert order == [0, 2, 1]
    costly = study.diversify([0, 1, 2], {0: 1., 1: .95, 2: .9},
                             {0: 2999, 1: 2, 2: 2}, terms, .3)
    assert sum({0: 2999, 1: 2, 2: 2}[i] for i in costly) <= 3000
