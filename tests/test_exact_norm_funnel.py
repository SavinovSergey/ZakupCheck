"""The diagnostic funnel must distinguish corpus, article and chunk failures."""

from __future__ import annotations

import pytest

from schemas.corpus import Chunk, NormUnit
from scripts.eval_exact_norm_funnel import budget_pack, diagnose, gold_cohort, is_match, paired_queries


BASE = "44FZ:2026-08-04:art.33"


def unit(suffix: str, level: str, parent: str | None = None) -> NormUnit:
    return NormUnit(norm_id=BASE + suffix, edition_id="2026-08-04", article="33",
                    part="1" if suffix else None, point="1" if suffix.endswith(":p.1") else None,
                    level=level, parent_norm_id=parent, text="law text", char_start=10, char_end=110, order=1)


def chunk(name: str, norm_id: str, text: str = "law text", start: int = 20, end: int = 70) -> Chunk:
    return Chunk(chunk_id=name, edition_id="2026-08-04", chunking="point", text=text,
                 char_start=start, char_end=end, norm_ids=[norm_id], max_chunk=700)


def test_part_accepts_child_point_but_point_requires_own_id() -> None:
    part = unit(":ch.1", "part", BASE)
    point = unit(":ch.1:p.1", "point", part.norm_id)
    units = {part.norm_id: part, point.norm_id: point}
    child_chunk = chunk("child", point.norm_id)
    parent_chunk = chunk("parent", part.norm_id)
    unrelated = chunk("other_article", "44FZ:2026-08-04:art.42:ch.1:p.1")
    assert is_match(part, child_chunk, units)
    assert is_match(part, parent_chunk, units)
    assert is_match(point, child_chunk, units)
    assert not is_match(point, parent_chunk, units)
    assert not is_match(part, unrelated, units)


def test_article_level_gold_is_outside_primary_exact_cohort() -> None:
    article = unit("", "article")
    point = unit(":ch.1:p.1", "point", BASE + ":ch.1")
    assert gold_cohort([point]) == "all_specific"
    assert gold_cohort([article, point]) == "mixed_article_gold"
    assert gold_cohort([article]) == "article_only"


def test_loss_order_and_strict_id_are_distinct() -> None:
    part = unit(":ch.1", "part", BASE)
    point = unit(":ch.1:p.1", "point", part.norm_id)
    units = {part.norm_id: part, point.norm_id: point}
    child = chunk("child", point.norm_id)
    noise = [chunk(f"noise-{i}", "44FZ:2026-08-04:art.42:ch.1:p.1") for i in range(20)]
    available = [child, *noise]
    assert diagnose(part, 1, [], [], units)["first_loss"] == "no_structural_chunk"
    assert diagnose(part, 11, available, available, units)["first_loss"] == "article_top10_miss"
    assert diagnose(part, 6, available, available, units, article_cutoff=5)["first_loss"] == "article_top5_miss"
    late = diagnose(part, 1, available, [*noise, child], units)
    assert late["first_loss"] == "chunk_top20_miss"
    assert late["hierarchy_rank"] == 21
    found = diagnose(part, 1, available, available, units)
    assert found["first_loss"] == "found"
    assert found["strict_id_rank"] is None
    assert found["span_coverage_top20"] == 0.5


def test_budget_miss_after_top20_hit() -> None:
    part = unit(":ch.1", "part", BASE)
    units = {part.norm_id: part}
    noise = [chunk(f"noise-{i}", "44FZ:2026-08-04:art.42:ch.1:p.1", "x" * 600)
             for i in range(15)]
    relevant = chunk("relevant", part.norm_id, "y" * 9)
    ranked = [*noise, relevant]
    assert budget_pack(ranked) == noise
    result = diagnose(part, 1, [relevant], ranked, units)
    assert result["top_k_hit"]["20"]
    assert result["first_loss"] == "budget_miss"


def test_paired_queries_share_exact_argument_and_reject_missing_claim() -> None:
    source = "Довод участника: одни и те же слова\nОспариваемое условие: спорное условие"
    paired = paired_queries(source)
    assert paired["argument_claim"].startswith(paired["argument"])
    assert paired["argument"] == "Довод участника: одни и те же слова"
    with pytest.raises(ValueError):
        paired_queries("Довод участника: одни и те же слова")
