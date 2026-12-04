from __future__ import annotations

import math

import pytest

from index.article_cards import ArticleCard
from index.article_condition import (
    article_metrics, blind_argument, candidate_articles, citation_group,
    rank_card_scores, render_query, representation_fusion, source_fusion,
)


def card(article: str, card_id: str) -> ArticleCard:
    return ArticleCard(article, article, card_id, "summary", card_id, "sha")


def test_blind_removes_direct_citations_not_claim() -> None:
    raw = "По п. 1 ч. 2 ст. 33 Закона № 44-ФЗ заказчик требует лицензию на лишние работы в п. 12.1 проекта контракта."
    blind = blind_argument(raw)
    assert "33" not in blind
    assert "лишние работы" in blind
    assert "п. 12.1 проекта контракта" in blind
    assert "105" not in blind_argument("Согласно ст. 105, 106 44-ФЗ условие незаконно")
    assert "106" not in blind_argument("Согласно ст. 105, 106 44-ФЗ условие незаконно")
    untouched = "Закон № 44-ФЗ:  лишняя лицензия в  п. 12.1 проекта контракта."
    assert blind_argument(untouched) == untouched
    assert "105-107" not in blind_argument("Руководствуясь статьями 105-107 Закона о контрактной системе, просим")


def test_citation_groups_and_mixed() -> None:
    assert citation_group("Оспариваем требование.", ["33"]) == ("none", False, [])
    assert citation_group("Нарушена ст. 33.", ["33"]) == ("correct", False, ["33"])
    assert citation_group("Нарушена ст. 31.", ["33"]) == ("wrong", False, ["31"])
    assert citation_group("Нарушены ст. 31 и ст. 33.", ["33"]) == ("correct", True, ["31", "33"])
    assert citation_group("Часть 1 статьи 36 Закона № 427-ФЗ устанавливает иное.", ["33"]) == ("none", False, [])
    assert citation_group("ст. 31 Закона о контрактной системе; ст. 52 ГрК РФ", ["31"]) == ("correct", False, ["31"])
    assert citation_group("Нарушены ст. 31, 33 Закона № 44-ФЗ.", ["33"]) == ("correct", True, ["31", "33"])
    assert citation_group("Нарушены статьи 31-33 Закона № 44-ФЗ.", ["32"]) == (
        "correct", True, ["31", "32", "33"]
    )


def test_query_keeps_complete_argument_and_all_claims() -> None:
    argument = "слово " * 300
    first = "условие " * 300
    second = "второе условие " * 300
    text, cut = render_query(argument, [first, second])
    assert not cut
    assert text == f"Довод участника: {argument.strip()}\nОспариваемое условие: {first.strip()}\n{second.strip()}"


def test_multi_cards_collapse_and_candidates_are_unique() -> None:
    cards = [card("33", "a"), card("33", "b"), card("42", "c")]
    assert rank_card_scores(cards, [1.0, 3.0, 2.0]) == ["33", "42"]
    assert candidate_articles(["33", "42"], ["42", "31"], 2) == ["33", "42", "31"]


def test_rrf_ties_deterministic() -> None:
    assert representation_fusion(["42", "33"], ["33", "42"]) == ["33", "42"]
    assert source_fusion(["42", "33"], ["33", "42"]) == ["33", "42"]


def test_binary_ndcg_single_and_multiple_gold() -> None:
    assert article_metrics(["33"], ["33", "42"]) == {"hit": 1.0, "recall": 1.0, "ndcg": 1.0}
    assert article_metrics(["33"], ["art.33", "art.42"])["hit"] == 1.0
    values = article_metrics(["33", "42"], ["31", "33", "49"])
    assert values["hit"] == 1.0 and values["recall"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert values["ndcg"] == pytest.approx((1 / math.log2(3)) / ideal)
    assert article_metrics(["33"], ["42"])["hit"] == 0.0
    with pytest.raises(ValueError):
        article_metrics(["33"], ["42", "42"])
