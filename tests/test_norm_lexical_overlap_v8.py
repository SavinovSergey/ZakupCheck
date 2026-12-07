"""Checks for the new retrieval signal and the frozen norm-level RRF contract."""

from types import SimpleNamespace

import pytest

from scripts import eval_norm_lexical_overlap_v8 as study


def test_short_norm_is_smoothed_and_common_terms_are_removed():
    units = {
        "one": SimpleNamespace(text="аукцион заказчик подает"),
        "two": SimpleNamespace(text="аукцион комиссия рассматривает заявку"),
        "three": SimpleNamespace(text="аукцион участник сроки"),
        **{f"other_{i}": SimpleNamespace(text=f"аукцион уникальное{i}") for i in range(7)},
    }
    vocab, idf, common = study.build_lexicon(units)
    assert "аукцион" in common
    assert "аукцион" not in vocab["one"]
    scores = study.overlap_scores("заказчик", ["one", "two"], vocab, idf, False)
    assert scores["one"] == pytest.approx(1 / 5)
    assert scores["two"] == 0


def test_overlap_vote_does_not_reward_zero_or_non_candidates():
    base = {1: .08, 2: .07, 3: .06}
    scores = study.add_overlap(base, {1: 0., 2: .4, 3: .2}, .5)
    assert scores[1] == base[1]
    assert scores[2] == pytest.approx(base[2] + .5 / 31)
    assert scores[3] == pytest.approx(base[3] + .5 / 32)


def test_quote_with_two_norm_ids_uses_best_combined_norm_not_sum():
    chunks = [SimpleNamespace(norm_ids=["a", "b"]), SimpleNamespace(norm_ids=["a"]),
              SimpleNamespace(norm_ids=["b"])]
    dense = [1., 2., 0.]
    lexical = [1., 0., 2.]
    reps = {"a": 0, "b": 0}
    scores = study.norm_fusion(chunks, [0, 1, 2], dense, lexical, reps)
    assert list(scores) == [0]
    assert scores[0] == pytest.approx(1 / 31 + 1 / 32)
