"""Source-grounded search views for law NormUnits.

Views are search data, never legal quotations. A view keeps the exact norm IDs
it can propose; citations must be fetched separately from the source corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from ingest.law.corpus import sliding_windows
from schemas.corpus import NormUnit

ARTICLE_REFERENCE = re.compile(r"\bстать(?:я|и|е|ю|ей|ёй|ею|ёю)\s+(\d+(?:\.\d+)?)", re.IGNORECASE)
WINDOW_SPECS = ((1500, 300), (2500, 500))


@dataclass(frozen=True)
class NormSearchView:
    view_id: str
    kind: str
    article: str
    text: str
    norm_ids: tuple[str, ...]


@dataclass(frozen=True)
class NormReference:
    source_norm_id: str
    target_article_norm_id: str
    quoted_text: str


def part_lead(part: NormUnit, children: list[NormUnit]) -> str:
    """Only the source text before the first child point is the part's lead."""
    if not children:
        return part.text.strip()
    positions = [part.text.find(child.text) for child in children]
    if any(position < 0 for position in positions):
        raise ValueError(f"point is not in source part text: {part.norm_id}")
    return part.text[:min(positions)].strip()


def short_source(text: str, limit: int = 320) -> str:
    """Extract a short verbatim cue; never manufacture a legal paraphrase."""
    source = text.strip()
    if len(source) <= limit:
        return source
    prefix = source[:limit]
    boundary = max(prefix.rfind(". "), prefix.rfind("; "), prefix.rfind("\n"))
    return prefix[:boundary + 1].strip() if boundary >= limit // 2 else prefix.strip()


def build_catalog(units: dict[str, NormUnit]) -> tuple[dict[str, list[NormSearchView]], list[NormReference]]:
    """Build exact, source-context and overlapping part-window views.

    Each window maps to its containing part and the actual point spans which
    overlap the window. Gold labels and query text are not inputs.
    """
    by_parent: dict[str, list[NormUnit]] = {}
    for unit in units.values():
        if unit.level == "point" and not unit.is_repealed:
            by_parent.setdefault(unit.parent_norm_id or "", []).append(unit)
    for children in by_parent.values():
        children.sort(key=lambda unit: unit.order)
    views: dict[str, list[NormSearchView]] = {
        "exact": [], "source_cue": [], "window_1500": [], "window_2500": []
    }
    references: list[NormReference] = []
    for unit in sorted(units.values(), key=lambda item: item.order):
        if unit.level == "article" or unit.is_repealed or not unit.text.strip():
            continue
        article_id = unit.norm_id.split(":ch.", 1)[0]
        article = units[article_id]
        title = article.title or ""
        views["exact"].append(NormSearchView(
            view_id=f"exact:{unit.norm_id}", kind="exact", article=unit.article,
            text=unit.text, norm_ids=(unit.norm_id,)))
        parent = units[unit.parent_norm_id] if unit.level == "point" else unit
        lead = part_lead(parent, by_parent.get(parent.norm_id, []))
        # The cue contains only source excerpts, with explicit structural labels.
        cue = "\n".join(piece for piece in (
            f"Статья {unit.article}. {title}".strip(),
            f"Часть {parent.part}. {short_source(lead)}" if lead else f"Часть {parent.part}.",
            f"Пункт {unit.point}. {short_source(unit.text)}" if unit.level == "point"
            else short_source(unit.text),
        ) if piece)
        views["source_cue"].append(NormSearchView(
            view_id=f"cue:{unit.norm_id}", kind="source_cue", article=unit.article,
            text=cue, norm_ids=(unit.norm_id,)))
        # A part repeats child text; take references from children and the lead,
        # avoiding duplicate edges inherited from the whole part.
        reference_text = lead if unit.level == "part" else unit.text
        for match in ARTICLE_REFERENCE.finditer(reference_text):
            target = f"44FZ:{unit.edition_id}:art.{match.group(1)}"
            if target in units and target != article_id:
                references.append(NormReference(unit.norm_id, target, match.group(0)))
        if unit.level != "part":
            continue
        children = by_parent.get(unit.norm_id, [])
        spans = []
        cursor = 0
        for child in children:
            start = unit.text.find(child.text, cursor)
            if start < 0:
                raise ValueError(f"point is not ordered within source part: {child.norm_id}")
            spans.append((start, start + len(child.text), child.norm_id))
            cursor = start + len(child.text)
        for size, overlap in WINDOW_SPECS:
            for number, (start, end, text) in enumerate(sliding_windows(unit.text, 0, size, overlap)):
                candidates = [unit.norm_id]
                candidates.extend(norm_id for a, b, norm_id in spans if a < end and b > start)
                views[f"window_{size}"].append(NormSearchView(
                    view_id=f"window{size}:{unit.norm_id}:{number}",
                    kind=f"window_{size}", article=unit.article, text=f"{title}\n{text}".strip(),
                    norm_ids=tuple(candidates)))
    if len({view.view_id for group in views.values() for view in group}) != sum(map(len, views.values())):
        raise ValueError("duplicate view ID")
    return views, references
