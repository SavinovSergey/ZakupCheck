"""Full-part evidence must quote actual source spans; bridge must use only frozen ranks."""

from types import SimpleNamespace

import pytest

from schemas.corpus import Chunk
from scripts.eval_parent_child_evidence_dev_v2 import (
    expand_one_part, full_part_evidence, reference_bridge,
)


def unit(norm_id: str, level: str, text: str, start: int, end: int,
         parent: str | None = None, order: int = 0) -> SimpleNamespace:
    return SimpleNamespace(norm_id=norm_id, level=level, text=text, char_start=start,
                           char_end=end, parent_norm_id=parent, order=order,
                           edition_id="2026-08-04")


def chunk(norm_id: str, start: int, end: int, index: int) -> Chunk:
    return Chunk(chunk_id=f"c{index}", edition_id="2026-08-04", chunking="point",
                 text="x" * (end - start), char_start=start, char_end=end, norm_ids=[norm_id])


def test_bridge_promotes_short_reference_only_when_referred_article_is_shortlisted() -> None:
    parent_a = "44FZ:2026-08-04:art.42:ch.2"
    parent_b = "44FZ:2026-08-04:art.33:ch.1"
    point = parent_a + ":p.1"
    other = parent_b + ":p.1"
    chunks = [chunk(point, 0, 20, 0), chunk(other, 20, 40, 1)]
    units = {point: unit(point, "point", "1) в соответствии со статьей 33 закона", 0, 20),
             other: unit(other, "point", "1) обычное положение", 20, 40)}
    # Direct parent rank 8 loses to parent rank 1, but article 33 at rank 1
    # provides a short second path (1 + local rank 1 + hop cost 3).
    parents = [parent_b] + [f"p{i}" for i in range(2, 8)] + [parent_a]
    child_orders = {parent_a: [0], parent_b: [1]}
    assert reference_bridge([1, 0], parents, child_orders, chunks, units,
                            ["art.33", "art.42"]) == [1, 0]
    assert reference_bridge([1, 0], parents, child_orders, chunks, units,
                            ["art.42", "art.33"]) == [1, 0]
    # A weaker direct candidate permits the bridge to change the order.
    far = [f"p{i}" for i in range(1, 7)] + [parent_b, parent_a]
    assert reference_bridge([1, 0], far, child_orders, chunks, units,
                            ["art.33", "art.42"]) == [0, 1]
    assert reference_bridge([1, 0], far, child_orders, chunks, units,
                            ["art.42"]) == [1, 0]


def test_full_part_evidence_contains_only_complete_descendants() -> None:
    parent = "44FZ:2026-08-04:art.42:ch.2"
    child = parent + ":p.1"
    outside = parent + ":p.2"
    text = "2. Полный текст части\n1) пункт"
    units = {parent: unit(parent, "part", text, 10, 10 + len(text)),
             child: unit(child, "point", "1) пункт", 30, 10 + len(text), parent, 1),
             outside: unit(outside, "point", "2) вне части", 100, 110, parent, 2)}
    evidence = full_part_evidence(parent, units)
    assert evidence is not None
    assert evidence.text == text
    assert evidence.norm_ids == [parent, child]
    assert evidence.char_start == 10 and evidence.char_end == 10 + len(text)
    order = [0, 1, 2]
    chunks = [chunk(child, 30, 10 + len(text), 0), chunk(child, 30, 10 + len(text), 1),
              chunk("44FZ:2026-08-04:art.33:ch.1:p.1", 200, 220, 2)]
    parents = [parent, parent, "44FZ:2026-08-04:art.33:ch.1"]
    result = expand_one_part(order, chunks, parents, units)
    assert [item.chunk_id for item in result] == ["full_part:" + parent, "c2"]
    units[child].text = "другой пункт"
    with pytest.raises(ValueError, match="complete descendant"):
        full_part_evidence(parent, units)
