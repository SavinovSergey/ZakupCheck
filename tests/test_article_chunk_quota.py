"""Reserved chunk slots must keep the article order and fixed total budget."""

from __future__ import annotations

import pytest

from scripts.eval_article_chunk_quota import reserve_chunks


def test_zero_quota_is_global_top20() -> None:
    ranking = list(range(25))
    articles = ["art.1", "art.2"]
    chunk_articles = ["art.1"] * 21 + ["art.2"] * 4
    assert reserve_chunks(ranking, articles, chunk_articles, quota=0) == ranking[:20]


def test_one_slot_rescues_second_article_without_expanding_pool() -> None:
    ranking = list(range(25))
    articles = ["art.1", "art.2"]
    chunk_articles = ["art.1"] * 21 + ["art.2"] * 4
    selected = reserve_chunks(ranking, articles, chunk_articles, quota=1)
    assert selected[:2] == [0, 21]
    assert len(selected) == 20
    assert len(set(selected)) == 20
    assert 21 in selected and 19 not in selected


def test_two_slots_reserve_per_article_then_fill_globally() -> None:
    ranking = list(range(12))
    articles = ["art.1", "art.2", "art.3"]
    chunk_articles = ["art.1"] * 8 + ["art.2"] * 3 + ["art.3"]
    selected = reserve_chunks(ranking, articles, chunk_articles, quota=2, limit=9)
    assert selected[:5] == [0, 1, 8, 9, 11]
    assert selected[5:] == [2, 3, 4, 5]
    assert len(selected) == 9


def test_rejects_invalid_candidate_set_or_overbooked_quota() -> None:
    with pytest.raises(ValueError):
        reserve_chunks([0, 1], ["art.1"], ["art.1", "art.2"], quota=1)
    with pytest.raises(ValueError):
        reserve_chunks([0, 1], ["art.1", "art.2"], ["art.1", "art.2"], quota=2, limit=3)
