"""Offline checks for search-only article-7 thematic cards."""

from __future__ import annotations

import pytest

from index.article_cards import ArticleCard, rank_cards
from schemas.corpus import NormUnit
from scripts.eval_article7_thematic_cards import FACETS, thematic_article7_cards


def _article7() -> NormUnit:
    return NormUnit(
        norm_id="44FZ:2026-08-04:art.7", edition_id="2026-08-04", article="7",
        level="article", title="Принципы открытости и прозрачности",
        text="Статья 7. Принципы открытости и прозрачности. 1. Информация должна быть полной и достоверной.",
        char_start=0, char_end=100, order=1,
    )


def _cards() -> list[ArticleCard]:
    return [
        ArticleCard("art.7", _article7().norm_id, "art.7:summary:0", "summary", "Сводка", "hash7"),
        ArticleCard("art.33", "44FZ:2026-08-04:art.33", "art.33:summary:0", "summary", "Другая", "hash33"),
    ]


def test_only_three_search_cards_are_appended() -> None:
    cards = _cards()
    result = thematic_article7_cards(cards, _article7())
    assert result[:2] == cards
    assert all(result[i] is cards[i] for i in range(2))
    assert len(result) == len(cards) + 3
    assert len(FACETS) == 3
    assert {card.kind for card in result[2:]} == {"retrieval_facet"}
    assert {card.norm_id for card in result[2:]} == {_article7().norm_id}
    assert {card.source_sha256 for card in result[2:]} == {"hash7"}
    assert len({card.card_id for card in result}) == len(result)


def test_max_card_score_is_collapsed_before_ranking() -> None:
    result = thematic_article7_cards(_cards(), _article7())
    ranking = rank_cards(result, [0.1, 0.8, 0.2, 0.9, 0.3])
    assert ranking == ["art.7", "art.33"]


def test_invalid_article_or_missing_summary_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected one"):
        thematic_article7_cards([], _article7())
    bad = _article7().model_copy(update={"article": "8"})
    with pytest.raises(ValueError, match="active article 7"):
        thematic_article7_cards(_cards(), bad)
