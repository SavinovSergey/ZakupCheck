from __future__ import annotations

import pytest

from index.article_cards import ArticleCard
from scripts.eval_article_rerank_top15_top20 import rank_pools


def test_nested_pool_reranking_uses_same_scores_without_leaking_later_candidates() -> None:
    candidates = [f"art.{i}" for i in range(1, 21)]
    structural = [ArticleCard(article, article, f"{article}:structural", "structural", article, "hash")
                  for article in candidates]
    summary = [ArticleCard(article, article, f"{article}:summary", "summary", article, "hash")
               for article in candidates]
    scores = [{card.card_id: float(int(card.article_id[4:])) for card in cards}
              for cards in (structural, summary)]

    ranked = rank_pools(candidates, [structural, summary], scores)

    assert len(ranked["rerank15"]) == 15
    assert len(ranked["rerank20"]) == 20
    assert set(ranked["rerank15"]) == set(candidates[:15])
    assert set(ranked["rerank20"]) == set(candidates)
    assert ranked["rerank15"][0] == "art.15"
    assert ranked["rerank20"][0] == "art.20"


def test_nested_pool_rejects_duplicate_candidates() -> None:
    with pytest.raises(ValueError, match="20 unique"):
        rank_pools(["art.1"] * 20, [[], []], [{}, {}])
