"""Local second-stage ranking must reset rank positions inside one article."""

from __future__ import annotations

import numpy as np
import pytest

from index.bm25 import Bm25Index
from schemas.corpus import Chunk, NormUnit
from scripts.eval_within_article_chunks import diagnose_local, local_rankings, rank_bucket


BASE = "44FZ:2026-08-04:art.33"


def chunk(index: int, text: str, norm_id: str) -> Chunk:
    return Chunk(chunk_id=f"c{index}", edition_id="2026-08-04", chunking="point",
                 text=text, char_start=index * 10, char_end=index * 10 + 10,
                 norm_ids=[norm_id], max_chunk=700)


def test_local_rankings_recompute_bm25_and_rrf_with_article_only() -> None:
    chunks = [chunk(0, "альфа", BASE + ":ch.1:p.1"),
              chunk(1, "бета", BASE + ":ch.1:p.2"),
              chunk(2, "гамма", BASE + ":ch.1:p.3"),
              chunk(3, "дельта", BASE + ":ch.1:p.4")]
    local = Bm25Index(chunks)
    dense = np.array([0.8, 0.2, 0.9, 0.1], dtype=np.float32)
    global_bm25 = np.array([0.5, 0.8, 0.1, 0.0], dtype=np.float32)
    rankings = local_rankings("альфа", dense, [0, 1, 2, 3], local, global_bm25, [1, 0, 2, 3])
    assert rankings["bm25"] == [0, 1, 2, 3]
    assert rankings["dense"] == [2, 0, 1, 3]
    assert rankings["global_bm25_filtered"] == [1, 0, 2, 3]
    assert rankings["global_rrf_filtered"] == [1, 0, 2, 3]
    assert set(rankings["rrf"]) == {0, 1, 2, 3}
    assert rankings["rrf"] != rankings["global_rrf_filtered"]


def test_local_rank_rejects_candidate_mismatch() -> None:
    local = Bm25Index([chunk(0, "а", BASE)])
    with pytest.raises(ValueError):
        local_rankings("а", np.array([1.0, 0.0]), [0, 1], local, np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        local_rankings("а", np.array([1.0]), [0], local, np.array([1.0]), [])


def test_part_hierarchy_and_exact_id_are_reported_separately() -> None:
    part = NormUnit(norm_id=BASE + ":ch.1", edition_id="2026-08-04", article="33",
                    part="1", level="part", parent_norm_id=BASE, text="law text",
                    char_start=0, char_end=20, order=1)
    point = NormUnit(norm_id=BASE + ":ch.1:p.1", edition_id="2026-08-04", article="33",
                     part="1", point="1", level="point", parent_norm_id=part.norm_id,
                     text="law text", char_start=0, char_end=10, order=2)
    chunks = [chunk(0, "law text", point.norm_id)]
    result = diagnose_local(part, [0], chunks, {part.norm_id: part, point.norm_id: point})
    assert result["hierarchy_rank"] == 1
    assert result["strict_id_rank"] is None
    assert result["span_coverage_20"] == 0.5
    assert rank_bucket(41) == ">40"
