"""Pure helpers for article-first retrieval with a contested notice condition."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from index.article_cards import ArticleCard, article_rrf, rank_cards
from index.bm25 import tokenize

ARTICLE_LABEL = r"(?:стать(?:я|и|е|ю|ёй|ей|ями|ям|ях)|статей|ст\.)"
ARTICLE_NUMBERS = r"\d+(?:\.\d+)?(?:\s*[-–—]\s*\d+(?:\.\d+)?|\s*(?:,|и)\s*\d+(?:\.\d+)?)*"
ARTICLE_REF = re.compile(rf"(?iu)\b{ARTICLE_LABEL}\s*({ARTICLE_NUMBERS})")
NUMBERED_REF = re.compile(
    rf"(?iu)\b(?:(?:пункт(?:а|е|ом|у|ы)?|п\.)\s*\d+(?:\.\d+)?\s*)?"
    rf"(?:(?:част(?:ь|и|ью)|ч\.)\s*\d+(?:\.\d+)?\s*)?"
    rf"{ARTICLE_LABEL}\s*{ARTICLE_NUMBERS}"
)
LAW_44 = re.compile(r"(?iu)(?:44\s*[-‑–—]?\s*ФЗ|закона\s*(?:№\s*)?44|контрактной\s+системе)")
OTHER_LAW = re.compile(r"(?iu)(?:\b(?:427|273|323)\s*[-‑–—]?\s*ФЗ|\b(?:ГК|КоАП|ГрК)\s*РФ)")


def blind_argument(raw: str) -> str:
    """Remove explicit numbered legal citations, without rewriting the claim."""
    return NUMBERED_REF.sub("", raw)


def citation_group(raw: str, gold_articles: Sequence[str]) -> tuple[str, bool, list[str]]:
    """Classify explicit article refs; ambiguous law attribution is audited separately."""
    refs = []
    for match in ARTICLE_REF.finditer(raw):
        left, right = max(0, match.start() - 100), min(len(raw), match.end() + 120)
        context = raw[left:right]

        def nearest(pattern: re.Pattern[str]) -> float:
            return min((max(0, start - marker.end(), marker.start() - end)
                        for marker in pattern.finditer(context)
                        for start, end in [(match.start() - left, match.end() - left)]), default=float("inf"))

        if nearest(OTHER_LAW) < nearest(LAW_44):
            continue
        numbers = re.sub(
            r"(\d+)\s*[-–—]\s*(\d+)",
            lambda span: ",".join(str(n) for n in range(int(span.group(1)), int(span.group(2)) + 1))
            if 0 <= int(span.group(2)) - int(span.group(1)) <= 20 else span.group(0),
            match.group(1),
        )
        refs.extend(re.findall(r"\d+(?:\.\d+)?", numbers))
    refs = list(dict.fromkeys(refs))
    if not refs:
        return "none", False, []
    # This dataset concerns 44-FZ; a nearby reference to another law must be
    # reviewed by the data audit, not silently counted as a 44-FZ citation.
    gold = set(gold_articles)
    correct = bool(gold.intersection(refs))
    return ("correct" if correct else "wrong"), correct and bool(set(refs) - gold), refs


def render_query(argument: str, claim_fragments: Sequence[str], *, max_tokens: int = 256) -> tuple[str, bool]:
    """Identical lexical-token budget and template for all retrievers."""
    if not argument.strip() or not claim_fragments or any(not part.strip() for part in claim_fragments):
        raise ValueError("argument and at least one claim fragment are required")
    if max_tokens < 16:
        raise ValueError("max_tokens must be at least 16")
    argument = argument.strip()
    claim = "\n".join(part.strip() for part in claim_fragments)
    # Reserve space for both sides: a long complaint must not erase the
    # contested notice condition from a truncated query.
    def clip(value: str, budget: int) -> tuple[str, bool]:
        matches = list(re.finditer(r"(?iu)[0-9a-zа-яё]+", value))
        if len(matches) <= budget:
            return value, False
        return value[: matches[budget - 1].end()], True

    argument, arg_cut = clip(argument, max_tokens // 2 - 3)
    claim, claim_cut = clip(claim, max_tokens - max_tokens // 2 - 3)
    return f"Довод участника: {argument}\nОспариваемое условие: {claim}", arg_cut or claim_cut


def rank_card_scores(cards: Sequence[ArticleCard], scores: Sequence[float]) -> list[str]:
    return rank_cards(cards, scores)


def representation_fusion(structural: Sequence[str], summary: Sequence[str]) -> list[str]:
    return article_rrf([structural, summary], weights=[1, 1], k=30, limit=len(set(structural) | set(summary)))


def source_fusion(dense: Sequence[str], bm25: Sequence[str]) -> list[str]:
    return article_rrf([dense, bm25], weights=[1, 1], k=30, limit=len(set(dense) | set(bm25)))


def candidate_articles(dense: Sequence[str], bm25: Sequence[str], n: int = 50) -> list[str]:
    if n < 0:
        raise ValueError("n must be non-negative")
    return list(dict.fromkeys([*dense[:n], *bm25[:n]]))


def article_metrics(gold_articles: Sequence[str], ranking: Sequence[str], k: int = 10) -> dict[str, float]:
    canonical = lambda value: value if value.startswith("art.") else f"art.{value}"
    gold = {canonical(value) for value in gold_articles}
    if not gold or len(set(ranking)) != len(ranking) or k <= 0:
        raise ValueError("gold must be nonempty, ranking unique, k positive")
    ranked = [canonical(value) for value in ranking[:k]]
    found = gold.intersection(ranked)
    dcg = sum(1 / math.log2(i + 2) for i, article in enumerate(ranked) if article in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return {"hit": float(bool(found)), "recall": len(found) / len(gold), "ndcg": dcg / idcg}


def lexical_overlap(left: str, right: str) -> float:
    """Conservative source-localization hint, never an automatic gold label."""
    a, b = set(tokenize(left)), set(tokenize(right))
    return len(a & b) / len(a) if a else 0.0
