from __future__ import annotations

from scripts.analyze_article_condition_rrf_errors import interleave, rank_band


def test_rank_bands_are_disjoint_at_boundaries() -> None:
    assert [rank_band(value) for value in (1, 10, 11, 20, 21, 50, 51, 84, None)] == [
        "1–10", "1–10", "11–20", "11–20", "21–50", "21–50", "51–84", "51–84", "absent"
    ]


def test_interleave_deduplicates_articles_without_losing_order() -> None:
    assert interleave(["art.1", "art.2", "art.3"], ["art.2", "art.4", "art.1"]) == [
        "art.1", "art.2", "art.4", "art.3"
    ]
