import numpy as np
import pytest

from scripts.eval_norm_bm25_length_v6 import penalize, rank_and_pack


def test_penalty_never_boosts_short_documents_or_creates_zero_score_matches():
    raw = np.array([4., 4., 4., 0.])
    for kind in ("power", "log"):
        adjusted = penalize(raw, [10, 50, 100, 200], 50, kind, 1, .5)
        assert np.all(adjusted <= raw)
        assert adjusted[0] == adjusted[1] == 4
        assert adjusted[2] < 4 and adjusted[3] == 0
    assert np.array_equal(penalize(raw, [10, 50, 100, 200], 50, "none", 1, 0), raw)


def test_penalty_changes_lexical_rank_before_fusion_with_fixed_dense():
    dense = np.array([2., 3., 1.])
    lexical = np.array([10., 8., 9.])
    indices = [0, 1, 2]
    costs = {0: 10, 1: 10, 2: 10}
    first = rank_and_pack(indices, set(indices), dense, lexical, costs, 0)
    adjusted = penalize(lexical, [200, 20, 20], 50, "power", 1, .5)
    second = rank_and_pack(indices, set(indices), dense, adjusted, costs, 0)
    assert first[3] == [0, 2, 1] and second[3] == [2, 1, 0]
    assert first[0][0] == 0 and second[0][0] == 1
    assert first[2] == second[2] == [1, 0, 2]
    assert np.array_equal(dense, np.array([2., 3., 1.]))
    assert np.array_equal(lexical, np.array([10., 8., 9.]))


@pytest.mark.parametrize("invalid", [-1, float("nan"), float("inf")])
def test_division_rejects_scores_that_could_invalidate_penalty(invalid):
    with pytest.raises(ValueError):
        penalize([invalid], [100], 50, "power", 1, .5)
