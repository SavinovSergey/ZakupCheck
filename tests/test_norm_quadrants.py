import pytest

from scripts.analyze_norm_quadrants import (
    CATEGORICAL, FeatureStats, cliff_delta, quadrant, replay_selection, validate_packs,
)


def test_target_and_prediction_are_independent_axes():
    assert [quadrant(y, p) for y, p in [(1, 1), (0, 1), (1, 0), (0, 0)]] == ["TP", "FP", "FN", "TN"]


def test_cliff_delta_handles_ties_symmetry_and_missing_groups():
    assert cliff_delta([1, 2], [2, 3]) == -.75
    assert cliff_delta([2, 3], [1, 2]) == .75
    assert cliff_delta([2, 2], [2]) == 0
    assert cliff_delta([], [2]) is None


def test_case_balancing_does_not_count_many_windows_as_many_cases():
    stats = FeatureStats()
    fields = {name: "test" for name in CATEGORICAL}
    for _ in range(10):
        stats.add("FN", "many_windows", {**fields, "chars": 100})
    stats.add("FN", "one_window", {**fields, "chars": 10})
    result = stats.summary()["numeric"]["chars"]["FN"]
    assert result["n"] == 11 and result["cases"] == 2
    assert result["mean"] == pytest.approx(1010 / 11)
    assert result["case_balanced_mean"] == 55


def test_replay_distinguishes_token_and_count_limits_and_can_skip_long_chunk():
    selected, decisions = replay_selection([0, 1, 2, 3], {0: 200, 1: 90, 2: 2, 3: 1},
                                          {0: 8, 1: 5, 2: 1, 3: 1}, budget=10, slots=2)
    assert selected == [0, 2]
    assert decisions[1]["selection_outcome"] == "token_budget"
    assert decisions[3]["selection_outcome"] == "chunk_limit"
    assert decisions[1]["tokens_remaining_before"] == 2


def test_pack_contract_rejects_case_loss_unknown_ids_duplicates_and_outside_pool():
    good = {"case_id": "case", "pool": ["a", "b"], "selected": ["a"]}
    assert validate_packs([good], {"case"}, {"a": 0, "b": 1})["case"] == good
    for rows in ([], [good, good], [{**good, "pool": ["x"]}],
                 [{**good, "selected": ["a", "a"]}], [{**good, "pool": ["b"]}]):
        with pytest.raises(ValueError):
            validate_packs(rows, {"case"}, {"a": 0, "b": 1})
