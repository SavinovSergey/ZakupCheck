"""Offline controls for article-level CE reranking."""

import pytest

from index.article_cards import ArticleCard
from scripts.eval_article_rerank_top10 import rerank_article_cards


def _card(article: str, suffix: str) -> ArticleCard:
    return ArticleCard(article, f"norm:{article}", f"{article}:{suffix}", suffix, suffix, "sha")


def test_reranking_collapses_multiple_cards_and_preserves_candidates() -> None:
    candidates = ["art.3", "art.2", "art.1"]
    structural = [_card(article, "structural") for article in candidates]
    summary = [_card("art.1", "a"), _card("art.1", "b"), _card("art.2", "a"), _card("art.3", "a")]
    ranked = rerank_article_cards(candidates, structural, summary, [0.1, 0.2, 0.3], [0.0, 0.9, 0.2, 0.1])
    assert ranked == ["art.1", "art.2", "art.3"]


def test_reranking_rejects_missing_articles_and_score_mismatch() -> None:
    with pytest.raises(ValueError, match="both representations"):
        rerank_article_cards(["art.1", "art.2"], [_card("art.1", "s")],
                             [_card("art.1", "m"), _card("art.2", "m")], [1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="score counts"):
        rerank_article_cards(["art.1"], [_card("art.1", "s")], [_card("art.1", "m")], [], [1.0])
