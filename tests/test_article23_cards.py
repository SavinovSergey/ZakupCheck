"""Offline checks for article-23 search-card ablations."""

from __future__ import annotations

import pytest

from index.article_cards import ArticleCard
from schemas.corpus import NormUnit
from scripts.eval_article23_cards import ARTICLE, FACET, METHODS, STAGES, article23_variants, summarize


def _article23() -> NormUnit:
    return NormUnit(
        norm_id="44FZ:2026-08-04:art.23", edition_id="2026-08-04", article="23",
        level="article", title="Идентификационный код закупки, каталог товаров, работ, услуг",
        text="Статья 23. Каталог товаров, работ, услуг.", char_start=0, char_end=42, order=1,
    )


def test_article23_variants_preserve_other_cards_and_source() -> None:
    old = [
        ArticleCard(ARTICLE, _article23().norm_id, "art.23:summary:0", "summary", "Сводка", "hash23"),
        ArticleCard("art.42", "art.42", "art.42:section:0", "section", "Другой текст", "hash42"),
    ]
    variants, facet = article23_variants(old, _article23())
    assert variants["baseline"] is old
    assert variants["verbatim"][1].text == _article23().text
    assert variants["verbatim"][0] is old[1]
    assert variants["facet"][:2] == old
    assert variants["verbatim_facet"][-2].text == _article23().text
    assert variants["verbatim_facet"][-1] == facet
    assert facet.kind == "retrieval_facet"
    assert facet.source_sha256 == "hash23"
    assert "КТРУ" in FACET


def test_article23_variants_require_one_article_summary() -> None:
    with pytest.raises(ValueError, match="one matching"):
        article23_variants([], _article23())


def test_summary_counts_gold_and_displacement() -> None:
    rows = [
        {"case_id": "a", "case_group_id": "a", "gold_articles": ["23"]},
        {"case_id": "b", "case_group_id": "b", "gold_articles": ["42"]},
    ]
    rankings = {}
    for case_id in ("a", "b"):
        rankings[f"{case_id}:blind"] = {}
        for stage in STAGES:
            ranking = (["art.23", "art.42"] if stage != "baseline" else ["art.42", "art.23"])
            rankings[f"{case_id}:blind"][stage] = {method: ranking for method in METHODS}
    result = summarize(rows, rankings, "blind")
    assert result["target"]["rrf_summary_dense_bm25"]["3"]["baseline"]["gold"] == 1
    assert result["methods"]["rrf_summary_dense_bm25"]["10"]["baseline"]["hit_count"] == 2
    assert result["gold_ranks"][0]["rrf_summary_dense_bm25"]["facet_both"] == 1
    assert result["methods"]["rrf_summary_dense_bm25"]["10"]["verbatim_facet_both"]["hit_count"] == 2
