"""Verify true constrained optimization and non-displacing dense reserve."""
import itertools
import random

import pytest

from scripts.eval_norm_budget_v5 import greedy, knapsack, safe_dense


def test_knapsack_matches_exhaustive_search_with_two_constraints():
    rng = random.Random(42)
    for _ in range(50):
        order = list(range(8))
        costs = {i: rng.randint(1, 15) for i in order}
        utility = {i: rng.random() for i in order}
        for protected in (0, 2):
            budget, slots = 35, 4
            choices = [comb for n in range(slots + 1)
                       for comb in itertools.combinations(order, n)
                       if set(order[:protected]) <= set(comb) and sum(costs[i] for i in comb) <= budget]
            expected = max(sum(utility[i] for i in comb) for comb in choices)
            selected = knapsack(order, costs, utility, protected, budget, slots)
            assert sum(utility[i] for i in selected) == pytest.approx(expected)
            assert set(order[:protected]) <= set(selected)
            assert len(selected) == len(set(selected)) <= slots
            assert sum(costs[i] for i in selected) <= budget


def test_safe_dense_keeps_existing_pack_and_skips_too_expensive_candidates():
    costs = {0: 7, 1: 2, 2: 5, 3: 1, 4: 1}
    pack = [0, 1]
    assert safe_dense(pack, [0, 2, 3, 4], costs, budget=10, slots=4) == [0, 1, 3]
    assert safe_dense(pack, [3, 4], costs, budget=20, slots=2) == pack
    assert pack == [0, 1]


def test_greedy_can_backfill_but_cannot_exceed_count_or_duplicate():
    assert greedy([0, 0, 1, 2, 3], {0: 7, 1: 5, 2: 1, 3: 1}, budget=9, slots=2) == [0, 2]


def test_protected_head_cannot_silently_exceed_budget():
    with pytest.raises(ValueError):
        knapsack([0, 1], {0: 12, 1: 1}, {0: 1., 1: 2.}, protected=1, budget=10)
