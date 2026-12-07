"""Candidate expansion keeps the old CE pool and respects local article depth."""

import pytest

from scripts.eval_deep_article_ce_pool import expand_pool


def test_expand_pool_preserves_old_candidates_and_article_order() -> None:
    articles = [f"art.{number}" for number in range(10)]
    local = {article: [20 + number, 40 + number] for number, article in enumerate(articles)}
    expected = [40, 20, 7, *(item for number in range(1, 10) for item in (20 + number, 40 + number))]
    assert expand_pool([40, 20, 7], articles, local, depth=2) == expected


def test_expand_pool_rejects_duplicate_old_candidates() -> None:
    articles = [f"art.{number}" for number in range(10)]
    with pytest.raises(ValueError):
        expand_pool([1, 1], articles, {article: [] for article in articles})
