"""Offline checks for the article-7 source-text ablation."""

from __future__ import annotations

import pytest

from scripts.eval_article7_verbatim import method_rankings, verbatim_article7_card
from index.article_cards import ArticleCard
from schemas.corpus import NormUnit


def _article7() -> NormUnit:
    return NormUnit(
        norm_id="44FZ:2026-08-04:art.7", edition_id="2026-08-04", article="7",
        level="article", title="Принципы открытости и прозрачности",
        text="Статья 7. Принципы открытости и прозрачности\n\n1. Информация должна быть полной и достоверной.",
        char_start=0, char_end=95, order=1,
    )


def test_verbatim_replaces_only_article7_summary() -> None:
    old = [
        ArticleCard("art.7", "44FZ:2026-08-04:art.7", "art.7:summary:0", "summary", "Сводка", "hash7"),
        ArticleCard("art.33", "44FZ:2026-08-04:art.33", "art.33:summary:0", "summary", "Другая", "hash33"),
    ]
    result = verbatim_article7_card(old, _article7())
    assert result[0] is old[1]
    assert result[1].card_id == "art.7:verbatim:0"
    assert result[1].text == _article7().text
    assert result[1].source_sha256 == "hash7"


def test_verbatim_rejects_missing_or_duplicate_summary() -> None:
    with pytest.raises(ValueError, match="expected one"):
        verbatim_article7_card([], _article7())


def test_method_rankings_return_unique_articles() -> None:
    rankings = method_rankings(
        ["art.7", "art.33", "art.42"], ["art.33", "art.7", "art.42"],
        ["art.42", "art.33", "art.7"],
    )
    assert set(rankings) == {"summary.dense", "bm25", "rrf_summary_dense_bm25"}
    assert all(len(ranking) == len(set(ranking)) for ranking in rankings.values())
