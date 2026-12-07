"""Pure, source-independent selection of one legal norm per structural part."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def part_id(norm_id: str) -> str:
    """Points compete with their parent part, not with other articles."""
    return norm_id.rsplit(":p.", 1)[0] if ":p." in norm_id else norm_id


def one_per_part(order: Sequence[str], scores: Mapping[str, float] | None = None) -> list[str]:
    """Keep the discovery order of parts and select one ID within each part.

    With no scores, the first discovered ID wins. Ties in a scored selector
    retain the original ID order. The input pool is never enlarged.
    """
    if len(set(order)) != len(order):
        raise ValueError("candidate IDs must be unique")
    if scores is not None and set(order) - set(scores):
        raise ValueError("missing candidate scores")
    groups: dict[str, list[str]] = {}
    for norm_id in order:
        groups.setdefault(part_id(norm_id), []).append(norm_id)
    return [max(ids, key=lambda norm_id: scores[norm_id]) if scores is not None else ids[0]
            for ids in groups.values()]


def local_rrf(order: Sequence[str], source_scores: Sequence[Mapping[str, float]], k: int = 60) -> dict[str, float]:
    """Fuse ranks only among candidates from the same structural part."""
    if not source_scores or k < 0:
        raise ValueError("source scores and a non-negative k are required")
    groups: dict[str, list[str]] = {}
    for norm_id in order:
        groups.setdefault(part_id(norm_id), []).append(norm_id)
    result: dict[str, float] = {}
    for ids in groups.values():
        for source in source_scores:
            if set(ids) - set(source):
                raise ValueError("missing candidate scores")
            ranking = sorted(ids, key=lambda norm_id: (-source[norm_id], ids.index(norm_id)))
            for rank, norm_id in enumerate(ranking, 1):
                result[norm_id] = result.get(norm_id, 0.0) + 1 / (k + rank)
    return result
