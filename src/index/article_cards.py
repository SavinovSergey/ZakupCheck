"""Article-level representations and deterministic ranking helpers.

These cards are retrieval aids, never legal evidence. The authoritative norm
text remains the edition's NormUnit corpus.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from index.bm25 import tokenize
from index.recall import article_key
from schemas.corpus import Chunk, NormUnit


@dataclass(frozen=True)
class ArticleCard:
    article_id: str
    norm_id: str
    card_id: str
    kind: str
    text: str
    source_sha256: str


def active_articles(path: Path) -> list[NormUnit]:
    units = [NormUnit.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(
        (unit for unit in units if unit.level == "article" and not unit.is_repealed),
        key=lambda unit: unit.order,
    )


def source_hash(unit: NormUnit) -> str:
    return hashlib.sha256(unit.text.encode("utf-8")).hexdigest()


def deterministic_card(unit: NormUnit, *, max_chars: int = 1700) -> ArticleCard:
    """Spread a fixed text budget across top-level parts, not just the preamble."""
    if unit.level != "article" or unit.is_repealed:
        raise ValueError("card requires an active article")
    title = unit.title or unit.text.splitlines()[0]
    paragraphs = [item.strip() for item in re.split(r"\n(?=\d+\.\s)", unit.text) if item.strip()]
    if not paragraphs:
        paragraphs = [unit.text]
    per_part = max(70, (max_chars - len(title) - 25) // len(paragraphs))
    snippets = [" ".join(part.split())[:per_part].rstrip(" ,;:") for part in paragraphs]
    text = f"Статья {unit.article}. {title}. " + " | ".join(snippets)
    return ArticleCard(
        article_id=article_key(unit.norm_id), norm_id=unit.norm_id,
        card_id=f"{article_key(unit.norm_id)}:structural", kind="structural",
        text=text[:max_chars], source_sha256=source_hash(unit),
    )


def summary_cards(unit: NormUnit, payload: dict) -> list[ArticleCard]:
    if payload.get("norm_id") != unit.norm_id or payload.get("source_sha256") != source_hash(unit):
        raise ValueError(f"summary source mismatch: {unit.norm_id}")
    summary = payload.get("summary")
    facets = payload.get("facets", [])
    if not isinstance(summary, str) or not 30 <= len(summary.strip()) <= 1400:
        raise ValueError("summary must be 30..1400 characters")
    if not isinstance(facets, list) or len(facets) > 3 or any(not isinstance(x, str) or not 20 <= len(x.strip()) <= 700 for x in facets):
        raise ValueError("facets must contain at most three 20..700-character strings")
    title = unit.title or unit.text.splitlines()[0]
    texts = [summary.strip(), *[x.strip() for x in facets]]
    return [
        ArticleCard(
            article_id=article_key(unit.norm_id), norm_id=unit.norm_id,
            card_id=f"{article_key(unit.norm_id)}:summary:{i}", kind="summary",
            text=f"Статья {unit.article}. {title}. {value}",
            source_sha256=source_hash(unit),
        )
        for i, value in enumerate(texts)
    ]


def section_cards(article: NormUnit, units: Sequence[NormUnit], *, max_chars: int = 1500) -> list[ArticleCard]:
    """Use a short part verbatim; split a long part into source-faithful point cards.

    The part's introductory sentence is repeated on point cards because it often
    states the legal obligation that the numbered points complete. No generated
    text or gold-case vocabulary is added.
    """
    if article.level != "article" or article.is_repealed or max_chars < 100:
        raise ValueError("active article and max_chars >= 100 required")
    parts = sorted((unit for unit in units if unit.parent_norm_id == article.norm_id
                    and unit.level == "part"), key=lambda unit: unit.order)
    if not parts:
        raise ValueError(f"no parts for {article.norm_id}")
    title = article.title or article.text.splitlines()[0]
    heading = f"Статья {article.article}. {title}."
    result: list[ArticleCard] = []
    digest = source_hash(article)

    def add_card(unit: NormUnit, text: str) -> None:
        # A source point can exceptionally exceed the budget. Split its exact
        # words without dropping the tail; every piece keeps the same locator.
        prefix = f"{heading} Часть {unit.part}."
        if unit.level == "point":
            prefix += f" Пункт {unit.point}."
        budget = max_chars - len(prefix) - 1
        if budget <= 0:
            raise ValueError("article heading exceeds card budget")
        words = text.split()
        pieces: list[str] = []
        current = ""
        for word in words:
            if len(word) > budget:
                raise ValueError(f"word exceeds card budget: {unit.norm_id}")
            candidate = f"{current} {word}" if current else word
            if len(candidate) > budget:
                pieces.append(current)
                current = word
            else:
                current = candidate
        if current:
            pieces.append(current)
        for index, piece in enumerate(pieces):
            locator = unit.norm_id.removeprefix(article.norm_id + ":")
            result.append(ArticleCard(
                article_id=article_key(article.norm_id), norm_id=unit.norm_id,
                card_id=f"{article_key(article.norm_id)}:section:{locator}:{index}",
                kind="section", text=f"{prefix} {piece}", source_sha256=digest,
            ))

    for part in parts:
        part_text = f"{heading} Часть {part.part}. {part.text.strip()}"
        if len(part_text) <= max_chars:
            add_card(part, part.text)
            continue
        points = sorted((unit for unit in units if unit.parent_norm_id == part.norm_id
                         and unit.level == "point"), key=lambda unit: unit.order)
        if not points:
            add_card(part, part.text)
            continue
        first = part.text.find(points[0].text)
        if first < 0:
            raise ValueError(f"point text not found inside {part.norm_id}")
        lead = part.text[:first].strip()
        for point in points:
            if point.text not in part.text:
                raise ValueError(f"point text not found inside {part.norm_id}: {point.norm_id}")
            add_card(point, f"{lead} {point.text}" if lead else point.text)
    return result


def card_chunks(cards: Sequence[ArticleCard], edition_id: str) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=card.card_id, edition_id=edition_id, chunking="article",
            text=card.text, char_start=0, char_end=len(card.text),
            norm_ids=[card.norm_id],
        )
        for card in cards
    ]


def rank_cards(cards: Sequence[ArticleCard], scores: Sequence[float]) -> list[str]:
    """Max-score aggregation for multi-card articles; stable article-id tie break."""
    if len(cards) != len(scores):
        raise ValueError("one score is required for every card")
    best: dict[str, float] = {}
    for card, score in zip(cards, scores, strict=True):
        best[card.article_id] = max(best.get(card.article_id, float("-inf")), float(score))
    return sorted(best, key=lambda article: (-best[article], article))


def article_rrf(
    rankings: Sequence[Sequence[str]], *, weights: Sequence[float],
    k: int = 30, limit: int = 10,
) -> list[str]:
    if len(rankings) != len(weights) or not rankings or k < 0 or limit < 0:
        raise ValueError("invalid RRF rankings, weights, k or limit")
    if any(weight < 0 for weight in weights):
        raise ValueError("RRF weights must be non-negative")
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if len(set(ranking)) != len(ranking):
            raise ValueError("article ranking contains duplicates")
        for rank, article in enumerate(ranking, 1):
            scores[article] = scores.get(article, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda article: (-scores[article], article))[:limit]


def hit_at_k(gold_norms: Sequence[str], ranking: Sequence[str], k: int = 10) -> bool:
    gold = {article_key(norm) for norm in gold_norms}
    if not gold:
        raise ValueError("gold norms required")
    return bool(gold.intersection(ranking[:k]))


def article_scores(gold_norms: Sequence[str], ranking: Sequence[str], k: int = 10) -> tuple[float, bool]:
    gold = {article_key(norm) for norm in gold_norms}
    if not gold:
        raise ValueError("gold norms required")
    found = gold.intersection(ranking[:k])
    return len(found) / len(gold), found == gold


def cards_fingerprint(cards: Sequence[ArticleCard]) -> str:
    content = json.dumps([card.__dict__ for card in cards], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
