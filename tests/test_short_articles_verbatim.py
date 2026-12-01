"""Offline controls for replacing short article summaries with source text."""

from __future__ import annotations

import pytest

from index.article_cards import ArticleCard, source_hash
from schemas.corpus import NormUnit
from scripts.eval_short_articles_verbatim import replace_short_summaries


def _unit(number: str, text: str) -> NormUnit:
    return NormUnit(
        norm_id=f"44FZ:2026-08-04:art.{number}", edition_id="2026-08-04",
        article=number, level="article", title=f"Статья {number}", text=text,
        char_start=0, char_end=len(text), order=int(number),
    )


def test_only_short_article_is_replaced_and_card_count_stays_fixed() -> None:
    short, long = _unit("7", "Полный исходный текст"), _unit("33", "Длинный текст" * 200)
    cards = [
        ArticleCard("art.7", short.norm_id, "art.7:summary:0", "summary", "Сводка", source_hash(short)),
        ArticleCard("art.33", long.norm_id, "art.33:summary:0", "summary", "Сводка", source_hash(long)),
    ]
    updated, articles = replace_short_summaries(cards, [short, long])
    assert articles == ["art.7"]
    assert len(updated) == len(cards)
    assert updated[0].text == short.text
    assert updated[0].kind == "verbatim"
    assert updated[1] is cards[1]


def test_duplicate_short_article_cards_are_rejected() -> None:
    unit = _unit("7", "Короткий текст")
    card = ArticleCard("art.7", unit.norm_id, "a", "summary", "Сводка", source_hash(unit))
    with pytest.raises(ValueError, match="exactly one"):
        replace_short_summaries([card, card], [unit])
