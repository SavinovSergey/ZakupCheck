"""Offline checks for article-first experiment scoring."""

from scripts.run_article_first_eval import fusion_miss_analysis, metrics


def test_metrics_use_all_cases_and_paired_case_groups() -> None:
    rows = [
        {"gold_norms": ["44FZ:2026-08-04:art.31"], "case_group_id": "g1"},
        {"gold_norms": ["44FZ:2026-08-04:art.42"], "case_group_id": "g1"},
        {"gold_norms": ["44FZ:2026-08-04:art.93", "44FZ:2026-08-04:art.95"], "case_group_id": "g2"},
    ]
    baseline = [["art.31"], ["art.31"], ["art.93"]]
    candidate = [["art.31"], ["art.42"], ["art.95", "art.93"]]

    result = metrics(rows, candidate, baseline)

    assert result["n"] == 3
    assert result["hit_count"] == 3
    assert result["hit_at10"] == 1.0
    assert result["article_r_at10"] == 1.0
    assert result["all_article_at10"] == 1.0
    assert result["delta_hit"] == 1 / 3
    assert result["delta_hit_ci95"][0] <= result["delta_hit"] <= result["delta_hit_ci95"][1]


def test_fusion_misses_distinguish_unretrieved_from_displaced() -> None:
    rows = [
        {"case_id": "a", "gold_norms": ["44FZ:2026-08-04:art.31"]},
        {"case_id": "b", "gold_norms": ["44FZ:2026-08-04:art.42"]},
    ]
    result = fusion_miss_analysis(
        rows,
        [["art.31"], ["art.31"]],
        [["art.93"], ["art.93"]],
        [["art.93"], ["art.93"]],
    )
    assert result["counts"] == {"both_representations_missed": 1, "fusion_displaced": 1}
    assert [item["reason"] for item in result["cases"]] == ["fusion_displaced", "both_representations_missed"]
