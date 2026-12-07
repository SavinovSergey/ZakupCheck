"""Context scoring preserves the cited chunk and CE uses an identical candidate pool."""

from __future__ import annotations

import pytest

from schemas.corpus import Chunk, NormUnit
from scripts.eval_contextual_chunk_rerank import ce_order, contextual_chunks, pool_union


BASE = "44FZ:2026-08-04:art.33"


def unit(norm_id: str, level: str, text: str, start: int, parent: str | None = None) -> NormUnit:
    return NormUnit(norm_id=norm_id, edition_id="2026-08-04", article="33",
                    part="1" if level != "article" else None,
                    point="1" if level == "point" else None, level=level,
                    parent_norm_id=parent, title="Правила закупки" if level == "article" else None,
                    text=text, char_start=start, char_end=start + len(text), order=start)


def test_context_adds_source_parent_lead_without_changing_citation_text() -> None:
    lead = "1. Заказчик обязан:\n"
    point_text = "1) опубликовать сведения;"
    article = unit(BASE, "article", "Статья 33. Правила закупки", 0)
    part = unit(BASE + ":ch.1", "part", lead + point_text, 100, BASE)
    point = unit(BASE + ":ch.1:p.1", "point", point_text, 100 + len(lead), part.norm_id)
    chunk = Chunk(chunk_id="c1", edition_id="2026-08-04", chunking="point", text=point_text,
                  char_start=point.char_start, char_end=point.char_end,
                  norm_ids=[point.norm_id], max_chunk=700)
    contextual = contextual_chunks([chunk], {u.norm_id: u for u in (article, part, point)})[0]
    assert contextual.text.startswith("Статья 33. Правила закупки.\nЧасть 1.\nПункт 1.\nВводная часть: 1. Заказчик обязан:")
    assert contextual.text.endswith("\n" + point_text)
    assert contextual.chunk_id == chunk.chunk_id
    assert contextual.norm_ids == chunk.norm_ids
    assert contextual.char_start == chunk.char_start
    assert chunk.text == point_text


def test_pool_union_keeps_baseline_candidates_and_deduplicates() -> None:
    assert pool_union([1, 2, 3], [3, 4, 5], limit=2) == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        pool_union([1], [2], limit=0)


def test_ce_ranking_uses_scores_with_corpus_index_ties() -> None:
    assert ce_order([0.3, 0.8, 0.8], [5, 3, 2]) == [2, 3, 5]
    with pytest.raises(ValueError):
        ce_order([0.3], [1, 2])
    with pytest.raises(ValueError):
        ce_order([0.3, 0.2], [1, 1])
