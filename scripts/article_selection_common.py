"""Shared article-stage evaluation helpers for the corrected law corpus."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import rank_cards, source_hash, summary_cards  # noqa: E402
from index.article_condition import article_metrics  # noqa: E402
from index.bm25 import tokenize  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article23_cards import article23_variants  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.eval_article7_thematic_cards import thematic_article7_cards  # noqa: E402
from scripts.eval_article_bm25_query_views_dev import query_view  # noqa: E402
from scripts.eval_article_length_penalty_dev import denominator  # noqa: E402
from scripts.eval_article_verbatim_bm25_dev import build_variants  # noqa: E402

SUMMARIES = ROOT / "data/analysis/article_summaries_deepseek.jsonl"


def metric(rows: list[dict], rankings: dict[str, list[str]], k: int) -> dict:
    values = [article_metrics(row["gold_articles"], rankings[row["case_id"]], k=k) for row in rows]
    return {"hit": int(sum(item["hit"] for item in values)),
            "recall": statistics.mean(item["recall"] for item in values),
            "ndcg": statistics.mean(item["ndcg"] for item in values),
            "all": sum(item["recall"] == 1 for item in values)}


def corrected_dense_cards(units: list[NormUnit]) -> list:
    """Rebind frozen summary metadata and verify the same retrieval texts."""
    rows = [json.loads(line) for line in SUMMARIES.read_text(encoding="utf-8").splitlines() if line]
    payloads = {row["norm_id"]: row for row in rows}
    articles = [unit for unit in units if unit.level == "article" and not unit.is_repealed]
    cards = []
    for unit in articles:
        payload = dict(payloads[unit.norm_id])
        payload["source_sha256"] = source_hash(unit)
        cards.extend(summary_cards(unit, payload))
    sectioned = replacement_cards(cards, units, max_chars=1500)
    article7 = next(unit for unit in articles if unit.article == "7")
    article23 = next(unit for unit in articles if unit.article == "23")
    with_f1 = thematic_article7_cards(sectioned, article7)[:len(sectioned) + 1]
    variants, _ = article23_variants(with_f1, article23)
    return variants["verbatim_facet"]


def article_bm25(rows: list[dict], units: list[NormUnit]) -> dict[str, list[str]]:
    cards = build_variants(units)["full_articles"]
    documents = [tokenize(card.text) for card in cards]
    average = statistics.mean(len(document) for document in documents)
    divisors = [denominator(len(document), average, 2.0, "log", 0.5)
                for document in documents]
    index = BM25Okapi(documents, k1=1.5, b=1.0, epsilon=0.25)
    return {
        row["case_id"]: rank_cards(cards, [float(score) / divisor
            for score, divisor in zip(index.get_scores(tokenize(query_view(row, "full", index))),
                                      divisors, strict=True)])
        for row in rows
    }
