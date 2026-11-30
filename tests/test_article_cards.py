"""Model-free checks for article representations and evaluation semantics."""

from __future__ import annotations

import pytest

from index.article_cards import ArticleCard, article_rrf, article_scores, deterministic_card, hit_at_k, rank_cards, section_cards, summary_cards
from schemas.corpus import NormUnit


def unit() -> NormUnit:
    return NormUnit(
        norm_id="44FZ:2026-08-04:art.42", edition_id="2026-08-04", article="42",
        level="article", title="Извещение", text="Статья 42. Извещение\n1. Первый предмет.\n2. Другой предмет.",
        char_start=0, char_end=62, order=1,
    )


def test_structural_card_covers_parts() -> None:
    card = deterministic_card(unit())
    assert card.article_id == "art.42"
    assert "Первый предмет" in card.text
    assert "Другой предмет" in card.text


def test_summary_rejects_changed_source() -> None:
    item = unit()
    with pytest.raises(ValueError, match="source mismatch"):
        summary_cards(item, {"norm_id": item.norm_id, "source_sha256": "wrong", "summary": "Это достаточно длинная сводка статьи закона."})


def test_multi_card_uses_best_score_and_stable_tie() -> None:
    cards = [
        ArticleCard("art.42", "44FZ:2026-08-04:art.42", "a", "summary", "x", "hash"),
        ArticleCard("art.42", "44FZ:2026-08-04:art.42", "b", "summary", "y", "hash"),
        ArticleCard("art.31", "44FZ:2026-08-04:art.31", "c", "summary", "z", "hash"),
    ]
    assert rank_cards(cards, [0.1, 0.9, 0.8]) == ["art.42", "art.31"]
    assert rank_cards(cards, [0.1, 0.8, 0.8]) == ["art.31", "art.42"]


def test_rrf_deduplicates_and_rejects_duplicate_source() -> None:
    ranks = article_rrf([["art.42", "art.31"], ["art.31", "art.42"]], weights=[1, 1])
    assert ranks == ["art.31", "art.42"]
    with pytest.raises(ValueError, match="duplicates"):
        article_rrf([["art.42", "art.42"]], weights=[1])


def test_hit_and_recall_differ_for_two_gold_articles() -> None:
    gold = ["44FZ:2026-08-04:art.42:ch.1", "44FZ:2026-08-04:art.31:ch.6"]
    assert hit_at_k(gold, ["art.42"])
    assert article_scores(gold, ["art.42"]) == (0.5, False)
    assert not hit_at_k(gold, ["art.93"])


def test_section_cards_keep_short_part_and_split_long_part_by_points() -> None:
    article = unit()
    lead = "1. Извещение должно содержать следующие сведения: "
    point12 = "12) Требования к участникам закупки и подтверждающие документы. "
    point15 = "15) Информация о запрете закупок иностранных товаров."
    long_part = NormUnit(
        norm_id=article.norm_id + ":ch.1", edition_id=article.edition_id,
        article="42", part="1", level="part", parent_norm_id=article.norm_id,
        text=lead + point12 + point15, char_start=0, char_end=200, order=2,
    )
    short_part = NormUnit(
        norm_id=article.norm_id + ":ch.2", edition_id=article.edition_id,
        article="42", part="2", level="part", parent_norm_id=article.norm_id,
        text="2. Заказчик прилагает описание объекта закупки.",
        char_start=200, char_end=250, order=5,
    )
    points = [NormUnit(
        norm_id=long_part.norm_id + f":p.{number}", edition_id=article.edition_id,
        article="42", part="1", point=number, level="point",
        parent_norm_id=long_part.norm_id, text=value,
        char_start=10, char_end=100, order=order,
    ) for order, (number, value) in enumerate((("12", point12), ("15", point15)), 3)]

    cards = section_cards(article, [article, short_part, points[1], long_part, points[0]], max_chars=150)
    assert {card.norm_id for card in cards} == {points[0].norm_id, points[1].norm_id, short_part.norm_id}
    assert all(len(card.text) <= 150 for card in cards)
    assert all("Статья 42. Извещение" in card.text for card in cards)
    assert "Извещение должно содержать" in next(card.text for card in cards if card.norm_id == points[1].norm_id)
    assert "описание объекта закупки" in next(card.text for card in cards if card.norm_id == short_part.norm_id)


def test_section_cards_reject_missing_point_source() -> None:
    article = unit()
    part = NormUnit(
        norm_id=article.norm_id + ":ch.1", edition_id=article.edition_id,
        article="42", part="1", level="part", parent_norm_id=article.norm_id,
        text="1. Извещение содержит очень длинный перечень требований к закупке и её участникам, а также другие сведения.",
        char_start=0, char_end=100, order=2,
    )
    point = NormUnit(
        norm_id=part.norm_id + ":p.1", edition_id=article.edition_id,
        article="42", part="1", point="1", level="point", parent_norm_id=part.norm_id,
        text="1) Другой текст.", char_start=10, char_end=30, order=3,
    )
    with pytest.raises(ValueError, match="not found"):
        section_cards(article, [part, point], max_chars=100)
