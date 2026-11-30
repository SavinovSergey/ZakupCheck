from __future__ import annotations

from scripts.analyze_article_condition_sources import audit, band


def test_rank_bands_cover_full_article_ranking() -> None:
    assert [band(rank) for rank in (1, 10, 11, 20, 21, 50, 51, 84)] == [
        "1-10", "1-10", "11-20", "11-20", "21-50", "21-50", "51-84", "51-84"
    ]


def test_source_audit_counts_paired_cases_without_model() -> None:
    articles = [f"art.{i}" for i in range(1, 13)]
    row = {"case_id": "c1", "case_group_id": "g1", "gold_articles": ["1"],
           "citation_group": "none", "blind_truncated": False, "blind_query": "довод и условие"}
    state = {"rows": {"c1:blind": {"rankings": {
        "summary.dense": articles,
        "bm25": articles[1:] + articles[:1],
    }}}}
    summary, cases = audit([row], state, "blind")
    assert summary["methods"]["summary.dense"]["hit"] == 1
    assert summary["methods"]["bm25"]["hit"] == 0
    assert summary["gold_support"] == {"art.1": 1}
    assert summary["source_union50_hit"] == 1
    assert summary["rrf_top50_hit"] == 1
    assert cases[0]["methods"]["summary.dense"]["gold_ranks"]["art.1"] == 1
    assert cases[0]["methods"]["bm25"]["gold_ranks"]["art.1"] == 12
