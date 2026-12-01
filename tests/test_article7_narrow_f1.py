from __future__ import annotations

import pytest

from index.article_cards import ArticleCard
from scripts.eval_article7_narrow_f1 import NARROW_F1, narrowed_card, summarize


def test_narrowed_card_changes_only_search_text() -> None:
    old = ArticleCard(
        article_id="art.7", norm_id="art.7", card_id="art.7:retrieval-facet:1",
        kind="retrieval_facet", text="Статья 7. Прежняя формулировка.", source_sha256="abc",
    )
    new = narrowed_card(old)
    assert new.card_id == old.card_id
    assert new.norm_id == old.norm_id
    assert new.source_sha256 == old.source_sha256
    assert new.text.endswith(NARROW_F1)
    assert "одно и то же условие" in new.text
    assert old.text == "Статья 7. Прежняя формулировка."


def test_narrowed_card_rejects_other_facets() -> None:
    old = ArticleCard(
        article_id="art.7", norm_id="art.7", card_id="art.7:retrieval-facet:2",
        kind="retrieval_facet", text="x", source_sha256="abc",
    )
    with pytest.raises(ValueError, match="f1"):
        narrowed_card(old)


def test_summary_tracks_gold_and_non_gold_article7() -> None:
    rows = [
        {"case_id": "a", "case_group_id": "a", "gold_articles": ["7"]},
        {"case_id": "b", "case_group_id": "b", "gold_articles": ["42"]},
    ]
    rankings = {
        "a:blind": {stage: {"summary.dense": ranking, "bm25": ranking,
                             "rrf_summary_dense_bm25": ranking}
                    for stage, ranking in (("none", ["art.42", "art.7"]),
                                           ("old_f1", ["art.7", "art.42"]),
                                           ("narrow_f1", ["art.7", "art.42"]))},
        "b:blind": {stage: {"summary.dense": ranking, "bm25": ranking,
                             "rrf_summary_dense_bm25": ranking}
                    for stage, ranking in (("none", ["art.42", "art.7"]),
                                           ("old_f1", ["art.7", "art.42"]),
                                           ("narrow_f1", ["art.42", "art.7"]))},
    }
    result = summarize(rows, rankings, "blind")
    assert result["article7"]["3"]["old_f1"]["gold"] == 1
    assert result["article7"]["3"]["old_f1"]["non_gold"] == 1
    assert result["article7"]["3"]["narrow_f1"]["non_gold"] == 1
    assert result["methods"]["rrf_summary_dense_bm25"]["10"]["narrow_f1"]["hit_count"] == 2
