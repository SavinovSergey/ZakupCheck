#!/usr/bin/env python3
"""Measure warm article-retrieval latency on the adjudicated dev queries.

Model loading, document encoding, and BM25 index construction are excluded.
Each query is encoded afresh. The five pipeline times are composed from the
measured sequential stages of the same query, so all methods share one run.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import rank_cards  # noqa: E402
from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.bm25 import tokenize  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_QUERY_PREFIX  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article_bm25_query_views_dev import query_view  # noqa: E402
from scripts.eval_article_dense_reserve_dev import top5_then_dense_tail  # noqa: E402
from scripts.eval_article_length_penalty_dev import denominator  # noqa: E402
from scripts.eval_article_verbatim_bm25_dev import build_variants  # noqa: E402
from scripts.run_frozen_article_rrf import (LOCAL_DENSE_MODEL, QUERY_MAX_TOKENS,  # noqa: E402
                                            build_representations, dense_query_windows,
                                            load_queries)
from scripts.validate_article_top5_selection_dev import bm25_restricted_selection  # noqa: E402

QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
SCENARIOS = ROOT / "data/analysis/simple_scenario_dev_gold_v2.jsonl"
SUMMARIES = ROOT / "data/analysis/article_summaries_deepseek.jsonl"
FROZEN_DIR = ROOT / "data/law/2026-08-04-frozen"
CORRECTED_DIR = ROOT / "data/law/2026-08-04"
FUSION = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
BM25_VIEWS = ROOT / "data/analysis/article_bm25_query_views_dev.json"
DENSE_RESERVE = ROOT / "data/analysis/article_dense_reserve_dev.json"
OUTPUT = ROOT / "data/analysis/article_selection_latency_dev.json"
STAGES = ("dense", "bm25", "rrf", "reserve", "conservative")
EXPECTED = {
    "queries": "4c7014674c6659faf75bf72c7d61017803418c40da432b1b672acbcb2bd59c6e",
    "gold_scenarios": "bbe74364f10d80be89443863d604aadb4ba2ca7d9e579d459b595262fbbfe93c",
    "summaries": "d0fca983b02b01a1207da3dc0be012462d93e3bed8efa514d1ec099377519749",
    "frozen_units": "c8287339c1139fda5853322658c3909121f3b7dbd14aff99c49146ab71a610df",
    "corrected_units": "a24917d32161cd35bbc3c25a36c3b164e0cd09c732f976454cdb6ac6969ee527",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or "unknown"


def score_one(row: dict, encoder, tokenizer, dense_cards, card_vectors,
              bm25_cards, bm25_index, divisors) -> tuple[dict[str, list[str]], dict[str, float], int]:
    query = row["blind_query"]
    started = time.perf_counter_ns()
    windows = dense_query_windows(query, tokenizer)
    vectors = normalize(encoder.encode(windows, prefix=DENSE_QUERY_PREFIX))
    dense = rank_cards(dense_cards, (card_vectors @ vectors.T).max(axis=1))
    after_dense = time.perf_counter_ns()

    tokens = tokenize(query_view(row, "full", bm25_index))
    scores = bm25_index.get_scores(tokens)
    bm25 = rank_cards(bm25_cards, [float(score) / divisor
                                   for score, divisor in zip(scores, divisors, strict=True)])
    after_bm25 = time.perf_counter_ns()

    rrf = source_fusion(dense, bm25)
    after_rrf = time.perf_counter_ns()
    reserve = top5_then_dense_tail(rrf, dense)
    after_reserve = time.perf_counter_ns()
    conservative = bm25_restricted_selection(reserve, dense, bm25, cutoff=3, margin=0)
    finished = time.perf_counter_ns()

    stage_ms = {name: (end - begin) / 1e6 for name, begin, end in zip(
        STAGES,
        (started, after_dense, after_bm25, after_rrf, after_reserve),
        (after_dense, after_bm25, after_rrf, after_reserve, finished), strict=True)}
    return ({"dense": dense, "bm25": bm25, "rrf": rrf, "baseline": reserve,
             "conservative": conservative}, stage_ms, len(windows))


def main() -> None:
    fusion = json.loads(FUSION.read_text(encoding="utf-8"))
    bm25_views = json.loads(BM25_VIEWS.read_text(encoding="utf-8"))
    reserve_saved = json.loads(DENSE_RESERVE.read_text(encoding="utf-8"))
    actual = {"queries": sha(QUERIES), "gold_scenarios": sha(SCENARIOS),
              "summaries": sha(SUMMARIES),
              "frozen_units": sha(FROZEN_DIR / "norm_units.jsonl"),
              "corrected_units": sha(CORRECTED_DIR / "norm_units.jsonl")}
    if actual != EXPECTED:
        raise ValueError("Benchmark inputs differ from the frozen dev configuration")
    if fusion["queries_sha256"] != actual["queries"] or fusion["corpus_sha256"] != actual["frozen_units"]:
        raise ValueError("Saved dense rankings belong to different inputs")
    if (bm25_views["queries_sha256"] != actual["queries"]
            or bm25_views["corpus_sha256"] != actual["frozen_units"]
            or reserve_saved["queries_sha256"] != actual["queries"]):
        raise ValueError("Saved BM25 or reserve rankings belong to different inputs")
    if not LOCAL_DENSE_MODEL.is_dir():
        raise FileNotFoundError(LOCAL_DENSE_MODEL)

    query_rows = {row["case_id"]: row for row in load_queries(QUERIES, None)}
    scenarios = {row["case_id"]: row for row in read_jsonl(SCENARIOS)}
    if len(scenarios) != 137 or not set(scenarios) <= set(query_rows):
        raise ValueError("Expected 137 adjudicated dev queries")
    rows = [query_rows[case_id] for case_id in sorted(scenarios)]
    if (set(fusion["cases"]) != set(query_rows)
            or set(bm25_views["rankings"]) != set(query_rows)
            or set(reserve_saved["rankings"]) != set(query_rows)):
        raise ValueError("Saved rankings do not cover the same dev queries")

    dense_cards = build_representations(FROZEN_DIR, SUMMARIES)[2]
    units = [NormUnit.model_validate(row) for row in read_jsonl(CORRECTED_DIR / "norm_units.jsonl")]
    bm25_cards = build_variants(units)["full_articles"]
    documents = [tokenize(card.text) for card in bm25_cards]
    mean_length = statistics.mean(len(document) for document in documents)
    divisors = [denominator(len(document), mean_length, 2.0, "log", 0.5)
                for document in documents]
    bm25_index = BM25Okapi(documents, k1=1.5, b=1.0, epsilon=0.25)

    encoder = SentenceTransformerEncoder(str(LOCAL_DENSE_MODEL), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    card_vectors = normalize(encoder.encode([card.text for card in dense_cards], prefix=""))
    tokenizer = encoder.model.tokenizer
    encoder.model.max_seq_length = QUERY_MAX_TOKENS
    encoder.max_tokens = QUERY_MAX_TOKENS

    for row in rows[:3]:
        score_one(row, encoder, tokenizer, dense_cards, card_vectors,
                  bm25_cards, bm25_index, divisors)

    cases = []
    selected_metrics = []
    for row in rows:
        case_id = row["case_id"]
        rankings, stages, windows = score_one(row, encoder, tokenizer, dense_cards, card_vectors,
                                              bm25_cards, bm25_index, divisors)
        expected_rankings = {"dense": fusion["cases"][case_id]["dense"],
                             "bm25": bm25_views["rankings"][case_id]["full_bm25"],
                             "rrf": bm25_views["rankings"][case_id]["full_rrf"],
                             "baseline": reserve_saved["rankings"][case_id]["new_3_1_tail5"]}
        if any(rankings[name] != saved for name, saved in expected_rankings.items()):
            mismatched = [name for name, saved in expected_rankings.items()
                          if rankings[name] != saved]
            raise ValueError(f"Ranking changed for {case_id}: {mismatched}")
        if (rankings["conservative"][:3] != rankings["baseline"][:3]
                or set(rankings["conservative"][:10]) != set(rankings["baseline"][:10])):
            raise ValueError(f"Conservative selection changed protected article slots: {case_id}")
        selected_metrics.append(article_metrics(scenarios[case_id]["target"]["gold_articles"],
                                               rankings["conservative"], k=5))
        elapsed = {"dense": stages["dense"], "bm25": stages["bm25"]}
        elapsed["rrf"] = elapsed["dense"] + elapsed["bm25"] + stages["rrf"]
        elapsed["baseline"] = elapsed["rrf"] + stages["reserve"]
        elapsed["conservative"] = elapsed["baseline"] + stages["conservative"]
        cases.append({"case_id": case_id, "query_windows": windows,
                      "stage_ms": stages, "method_ms": elapsed})
        if len(cases) % 10 == 0 or len(cases) == len(rows):
            print(f"timed {len(cases)}/{len(rows)}", flush=True)

    methods = {}
    if (int(sum(item["hit"] for item in selected_metrics)) != 129
            or not np.isclose(statistics.mean(item["recall"] for item in selected_metrics),
                              0.8905109489051095)):
        raise ValueError("Selected dev metric did not replay")
    for name in ("dense", "bm25", "rrf", "baseline", "conservative"):
        values = [case["method_ms"][name] for case in cases]
        methods[name] = {"p50_ms": float(np.percentile(values, 50, method="linear")),
                         "p95_ms": float(np.percentile(values, 95, method="linear")),
                         "max_ms": max(values)}
    result = {"split": "dev", "cases": len(cases), "warmup_queries": 3,
              "input_sha256": actual, "model": str(LOCAL_DENSE_MODEL),
              "device": "cpu", "cpu": cpu_name(), "logical_cpus": os.cpu_count(),
              "platform": platform.platform(), "query_max_tokens": QUERY_MAX_TOKENS,
              "dense_cards": len(dense_cards), "bm25_articles": len(bm25_cards),
              "latency_scope": "warm query encoding and ranking; startup, document encoding and index build excluded",
              "quantile": "numpy.percentile(method=linear)",
              "method_summary": methods, "case_timings": cases}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(methods, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
