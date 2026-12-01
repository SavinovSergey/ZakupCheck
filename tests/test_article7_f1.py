"""Offline source-isolation check for the article-7 f1 audit."""

from scripts.analyze_article7_f1 import f1_fusions
from index.article_condition import source_fusion


def test_f1_fusions_hold_one_source_fixed() -> None:
    pair = {
        "none": {"summary.dense": ["art.7", "art.33", "art.42"],
                 "bm25": ["art.42", "art.33", "art.7"]},
        "f1": {"summary.dense": ["art.33", "art.7", "art.42"],
               "bm25": ["art.7", "art.42", "art.33"]},
    }
    result = f1_fusions(pair)
    assert set(result) == {"baseline", "dense_f1", "bm25_f1", "both_f1"}
    assert result["baseline"] == source_fusion(pair["none"]["summary.dense"], pair["none"]["bm25"])
    assert result["dense_f1"] == source_fusion(pair["f1"]["summary.dense"], pair["none"]["bm25"])
    assert result["bm25_f1"] == source_fusion(pair["none"]["summary.dense"], pair["f1"]["bm25"])
    assert result["both_f1"] == source_fusion(pair["f1"]["summary.dense"], pair["f1"]["bm25"])
    assert all(len(ranking) == len(set(ranking)) for ranking in result.values())
