#!/usr/bin/env python3
"""Evaluate structural and LLM article cards on frozen blind queries.

Stages: prepare (BM25/dense + locked baseline), ce (resumable FP32 scoring),
report (dev model selection). All case-level state is gitignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import (  # noqa: E402
    ArticleCard, active_articles, article_rrf, article_scores, card_chunks,
    cards_fingerprint, deterministic_card, hit_at_k, rank_cards, summary_cards,
)
from index.bm25 import Bm25Index, load_chunks  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, corpus_fingerprint, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.eval_tables import load_verified, query_text  # noqa: E402
from index.fusion import fuse_article_rankings, project_article_ranking  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.rerank import (  # noqa: E402
    SentenceTransformerCrossEncoder, article_candidate_map,
    article_candidate_pool_from_map, rank_articles_by_best_chunk,
    source_quota_articles,
)
from index.recall import article_key  # noqa: E402

CE_MODEL = "qilowoq/bge-reranker-v2-m3-en-ru"
K = 10
SEED = 20261008


def load_cards(edition_dir: Path, summaries_path: Path) -> dict[str, list[ArticleCard]]:
    units = active_articles(edition_dir / "norm_units.jsonl")
    if len(units) != 84:
        raise ValueError(f"expected 84 active articles, found {len(units)}")
    structural = [deterministic_card(unit) for unit in units]
    summaries = {}
    for line in summaries_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["norm_id"] in summaries:
                raise ValueError("duplicate generated summary")
            summaries[row["norm_id"]] = row
    if set(summaries) != {unit.norm_id for unit in units}:
        raise ValueError(f"summary coverage is {len(summaries)}/{len(units)}")
    generated = [card for unit in units for card in summary_cards(unit, summaries[unit.norm_id])]
    return {"structural": structural, "summary": generated}


def load_cases(cases_dir: Path, split: str) -> list:
    cases = [case for case in load_verified(cases_dir) if case.split == split]
    expected = {"dev": 52, "eval": 22}[split]
    if len(cases) != expected:
        raise ValueError(f"expected {expected} {split} cases, got {len(cases)}")
    return sorted(cases, key=lambda case: case.case_id)


def baseline_first_pool(dense_full: list, bm25_articles_full: list, bm25_evidence_full: list) -> tuple[list[str], list[str], list[str], list]:
    dense_articles = project_article_ranking(dense_full, pool=len(dense_full))[:50]
    bm25_articles = project_article_ranking(bm25_articles_full, pool=len(bm25_articles_full))[:50]
    candidates = source_quota_articles(dense_articles, bm25_articles, dense_quota=10, bm25_quota=10)
    first_map = article_candidate_map([dense_full, bm25_evidence_full], candidates, per_article=2)
    first_pool = article_candidate_pool_from_map(first_map, candidates, per_article=2)
    return dense_articles, bm25_articles, candidates, first_pool


def locked_baseline(dense_full: list, bm25_articles_full: list, bm25_evidence_full: list, cache: dict) -> list[str]:
    dense_articles, bm25_articles, candidates, first_pool = baseline_first_pool(
        dense_full, bm25_articles_full, bm25_evidence_full,
    )
    missing = [chunk.chunk_id for chunk in first_pool if chunk.chunk_id not in cache]
    if missing:
        raise ValueError(f"locked CE cache lacks {len(missing)} first-pass pairs")
    ce_articles, _ = rank_articles_by_best_chunk(
        first_pool, {chunk.chunk_id: float(cache[chunk.chunk_id]) for chunk in first_pool}, candidates,
    )
    return fuse_article_rankings(
        [dense_articles, bm25_articles, ce_articles], candidates=candidates,
        weights=[1, 1, 2], k=30, limit=10,
    )


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(args: argparse.Namespace) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    cases = load_cases(args.cases_dir, args.split)
    if args.split == "eval":
        frozen = json.loads(args.frozen_result.read_text(encoding="utf-8"))
        if frozen.get("split") != "dev" or frozen["results"][frozen["winner"]]["hit_count"] < 47:
            raise ValueError("eval is locked until a dev winner reaches 47/52 Hit@10")
    cards = load_cards(args.edition_dir, args.summaries)
    chunks700 = load_chunks(args.edition_dir / "chunks_structural_m700.jsonl")
    chunks1500 = load_chunks(args.edition_dir / "chunks_structural_m1500.jsonl")
    encoder = SentenceTransformerEncoder(
        str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512,
    )
    dense_baseline = DenseIndex.load_cached(
        chunks700, encoder, cache_dir=args.edition_dir / "dense",
        model_name=DENSE_MODEL, max_chunk=700,
    )
    if dense_baseline is None:
        raise FileNotFoundError("locked dense m700 cache missing")
    bm25_article_index = Bm25Index(chunks1500)
    bm25_evidence_index = Bm25Index(chunks700)
    card_chunks_by_kind = {kind: card_chunks(items, cases[0].edition_id) for kind, items in cards.items()}
    card_bm25 = {kind: Bm25Index(chunks) for kind, chunks in card_chunks_by_kind.items()}
    card_vectors = {
        kind: normalize(encoder.encode([card.text for card in items], prefix=""))
        for kind, items in cards.items()
    }
    baseline_cache = json.loads(args.baseline_cache.read_text(encoding="utf-8"))
    if baseline_cache.get("precision") != "fp32" or baseline_cache.get("corpus_fingerprint") != corpus_fingerprint(chunks700):
        raise ValueError("locked baseline cache corpus mismatch")
    baseline_scores = baseline_cache.get("splits", {}).get(args.split, {})
    baseline_scorer = None
    rows = []
    for index, case in enumerate(cases, 1):
        query = query_text(case, "blind")
        started = time.perf_counter()
        query_vec = normalize(encoder.encode([query], prefix=DENSE_QUERY_PREFIX))[0]
        encoding_ms = round((time.perf_counter() - started) * 1000, 1)
        rankings = {}
        timings = {}
        for kind, items in cards.items():
            begin = time.perf_counter()
            bm25 = card_bm25[kind].search(query, len(items))
            rankings[f"{kind}.bm25"] = project_article_ranking(bm25, pool=len(bm25))
            timings[f"{kind}.bm25"] = round((time.perf_counter() - begin) * 1000, 1)
            begin = time.perf_counter()
            rankings[f"{kind}.dense"] = rank_cards(items, card_vectors[kind] @ query_vec)
            timings[f"{kind}.dense"] = round((time.perf_counter() - begin) * 1000, 1)
        baseline = None
        baseline_ce = None
        if case.case_id in baseline_scores:
            dense_full = dense_baseline.search(query, len(chunks700))
            bm25_full = bm25_article_index.search(query, len(chunks1500))
            bm25_evidence = bm25_evidence_index.search(query, len(chunks700))
            baseline_ce = baseline_scores[case.case_id]
            baseline = locked_baseline(dense_full, bm25_full, bm25_evidence, baseline_ce)
        elif args.split == "eval":
            dense_full = dense_baseline.search(query, len(chunks700))
            bm25_full = bm25_article_index.search(query, len(chunks1500))
            bm25_evidence = bm25_evidence_index.search(query, len(chunks700))
            _, _, _, first_pool = baseline_first_pool(dense_full, bm25_full, bm25_evidence)
            if baseline_scorer is None:
                baseline_scorer = SentenceTransformerCrossEncoder(str(args.ce_model), max_length=512, batch_size=args.batch_size)
            values = baseline_scorer.score(query, first_pool)
            baseline_ce = {chunk.chunk_id: float(score) for chunk, score in zip(first_pool, values, strict=True)}
            baseline = locked_baseline(dense_full, bm25_full, bm25_evidence, baseline_ce)
        rows.append({
            "case_id": case.case_id, "case_group_id": case.case_group_id,
            "gold_norms": case.gold_norms, "query": query,
            "rankings": rankings, "baseline": baseline,
            "baseline_ce_scores": baseline_ce if args.split == "eval" else None,
            "timings_ms": timings, "query_encoding_ms": encoding_ms,
        })
        if index % 10 == 0 or index == len(cases):
            print(f"prepared {index}/{len(cases)}", flush=True)
    output = {
        "version": 1, "split": args.split,
        "edition_id": cases[0].edition_id,
        "norm_units_sha256": hashlib.sha256((args.edition_dir / "norm_units.jsonl").read_bytes()).hexdigest(),
        "dense_model": DENSE_MODEL,
        "cross_encoder_model": CE_MODEL,
        "cards_fingerprint": {kind: cards_fingerprint(items) for kind, items in cards.items()},
        "card_counts": {kind: len(items) for kind, items in cards.items()},
        "rows": rows,
    }
    if args.split == "dev":
        hits = sum(hit_at_k(row["gold_norms"], row["baseline"]) for row in rows)
        recalls = [article_scores(row["gold_norms"], row["baseline"])[0] for row in rows]
        if hits != 39 or abs(sum(recalls) / len(rows) - 0.7307692307692307) > 1e-9:
            raise ValueError(f"locked baseline mismatch: Hit@10={hits}, article R@10={sum(recalls)/len(rows):.6f}")
        print("locked baseline reproduced: Hit@10=39/52 article R@10=0.730769", flush=True)
    save_json(args.state, output)


def score_ce(args: argparse.Namespace) -> None:
    state = json.loads(args.state.read_text(encoding="utf-8"))
    cards = load_cards(args.edition_dir, args.summaries)
    if state["cards_fingerprint"] != {kind: cards_fingerprint(items) for kind, items in cards.items()}:
        raise ValueError("card cache changed after prepare")
    # Score every article globally first, then the additional thematic cards.
    # Keeping facets in a separate cache field lets an interrupted run resume.
    ce_cards = {
        "structural": cards["structural"],
        "summary": [card for card in cards["summary"] if card.card_id.endswith(":0")],
        "summary_facets": [card for card in cards["summary"] if not card.card_id.endswith(":0")],
    }
    chunks = {kind: card_chunks(items, state["edition_id"]) for kind, items in ce_cards.items()}
    scores = {
        "version": 1, "cards_fingerprint": state["cards_fingerprint"],
        "max_length": args.max_length, "model": CE_MODEL, "precision": "fp32", "cases": {},
    }
    if args.ce_cache.exists():
        scores = json.loads(args.ce_cache.read_text(encoding="utf-8"))
        if scores["cards_fingerprint"] != state["cards_fingerprint"] or scores.get("max_length") != args.max_length:
            raise ValueError("stale CE card score cache")
        if scores.get("model", CE_MODEL) != CE_MODEL or scores.get("precision", "fp32") != "fp32":
            raise ValueError("CE model or precision changed")
        scores.setdefault("model", CE_MODEL)
        scores.setdefault("precision", "fp32")
    scorer = SentenceTransformerCrossEncoder(str(args.ce_model), max_length=args.max_length, batch_size=args.batch_size)
    total = len(state["rows"])
    for index, row in enumerate(state["rows"], 1):
        case_scores = scores["cases"].setdefault(row["case_id"], {})
        for kind, items in ce_cards.items():
            if kind in case_scores:
                continue
            started = time.perf_counter()
            values = scorer.score(row["query"], chunks[kind])
            if len(values) != len(items):
                raise ValueError("CE returned wrong score count")
            case_scores[kind] = {
                "scores": [float(value) for value in values],
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
            save_json(args.ce_cache, scores)
        if index % 5 == 0 or index == total:
            print(f"CE scored {index}/{total}", flush=True)


def metrics(rows: list[dict], rankings: list[list[str]], baseline: list[list[str]]) -> dict:
    hits = [float(hit_at_k(row["gold_norms"], rank)) for row, rank in zip(rows, rankings, strict=True)]
    recalls = [article_scores(row["gold_norms"], rank)[0] for row, rank in zip(rows, rankings, strict=True)]
    all_hits = [article_scores(row["gold_norms"], rank)[1] for row, rank in zip(rows, rankings, strict=True)]
    base_hits = [float(hit_at_k(row["gold_norms"], rank)) for row, rank in zip(rows, baseline, strict=True)]
    base_recalls = [article_scores(row["gold_norms"], rank)[0] for row, rank in zip(rows, baseline, strict=True)]
    base_all_hits = [float(article_scores(row["gold_norms"], rank)[1]) for row, rank in zip(rows, baseline, strict=True)]
    groups = [row["case_group_id"] for row in rows]
    hit_ci = paired_group_bootstrap(base_hits, hits, groups, seed=SEED)
    recall_ci = paired_group_bootstrap(base_recalls, recalls, groups, seed=SEED)
    all_ci = paired_group_bootstrap(base_all_hits, all_hits, groups, seed=SEED)
    return {
        "hit_count": int(sum(hits)), "n": len(rows), "hit_at10": sum(hits) / len(rows),
        "article_r_at10": sum(recalls) / len(rows), "all_article_at10": sum(all_hits) / len(rows),
        "delta_hit": hit_ci.mean_delta, "delta_hit_ci95": [hit_ci.low, hit_ci.high],
        "delta_article_r": recall_ci.mean_delta, "delta_article_r_ci95": [recall_ci.low, recall_ci.high],
        "delta_all_article": all_ci.mean_delta, "delta_all_article_ci95": [all_ci.low, all_ci.high],
    }


def fusion_miss_analysis(
    rows: list[dict], structural: list[list[str]], summary: list[list[str]],
    fused: list[list[str]],
) -> dict:
    """Assign each fused top-10 miss one mutually exclusive explanation."""
    cases = []
    counts = {"both_representations_missed": 0, "fusion_displaced": 0}
    for row, first, second, combined in zip(rows, structural, summary, fused, strict=True):
        if hit_at_k(row["gold_norms"], combined):
            continue
        first_hit = hit_at_k(row["gold_norms"], first)
        second_hit = hit_at_k(row["gold_norms"], second)
        reason = "fusion_displaced" if first_hit or second_hit else "both_representations_missed"
        counts[reason] += 1
        cases.append({
            "case_id": row["case_id"], "reason": reason,
            "structural_hit": first_hit, "summary_hit": second_hit,
        })
    return {"counts": counts, "cases": cases}


def report(args: argparse.Namespace) -> None:
    state = json.loads(args.state.read_text(encoding="utf-8"))
    ce = json.loads(args.ce_cache.read_text(encoding="utf-8"))
    cards = load_cards(args.edition_dir, args.summaries)
    if ce["cards_fingerprint"] != state["cards_fingerprint"] or ce.get("max_length") != args.max_length:
        raise ValueError("stale CE scores")
    rows = state["rows"]
    if any(not row["baseline"] for row in rows):
        raise ValueError("baseline rankings required before report")
    by_case = {}
    for row in rows:
        entry = dict(row["rankings"])
        ce_case = ce["cases"].get(row["case_id"], {})
        for kind, items in cards.items():
            if kind not in ce_case:
                raise ValueError(f"missing CE scores for {row['case_id']} {kind}")
            if kind == "summary":
                if "summary_facets" not in ce_case:
                    raise ValueError(f"missing CE facet scores for {row['case_id']}")
                global_cards = [card for card in items if card.card_id.endswith(":0")]
                facet_cards = [card for card in items if not card.card_id.endswith(":0")]
                scored_cards = global_cards + facet_cards
                scores = ce_case[kind]["scores"] + ce_case["summary_facets"]["scores"]
            else:
                scored_cards = items
                scores = ce_case[kind]["scores"]
            entry[f"{kind}.ce"] = rank_cards(scored_cards, scores)
        by_case[row["case_id"]] = entry
    labels = [f"{kind}.{method}" for kind in cards for method in ("bm25", "dense", "ce")]
    variants = {label: [by_case[row["case_id"]][label] for row in rows] for label in labels}
    for method in ("bm25", "dense", "ce"):
        for weights in ((1, 1), (2, 1), (1, 2)):
            label = f"rrf.{method}.{weights[0]}:{weights[1]}"
            variants[label] = [
                article_rrf(
                    [by_case[row["case_id"]][f"structural.{method}"], by_case[row["case_id"]][f"summary.{method}"]],
                    weights=weights, k=30, limit=84,
                )
                for row in rows
            ]
    baseline = [row["baseline"] for row in rows]
    if state["split"] == "eval":
        frozen = json.loads(args.frozen_result.read_text(encoding="utf-8"))
        if frozen.get("split") != "dev" or frozen["results"][frozen["winner"]]["hit_count"] < 47:
            raise ValueError("eval requires a frozen dev winner at 47/52 or better")
        if frozen["cards_fingerprint"] != state["cards_fingerprint"]:
            raise ValueError("article cards changed since dev selection")
        winner = frozen["winner"]
        if winner.startswith("rrf.baseline+"):
            _, _, suffix = winner.partition("rrf.baseline+")
            inner, weights_text = suffix.rsplit(".", 1)
            weights = tuple(int(value) for value in weights_text.split(":"))
            variants[winner] = [
                article_rrf([row["baseline"], variants[inner][i]], weights=weights, k=30, limit=84)
                for i, row in enumerate(rows)
            ]
        elif winner == "locked_baseline":
            variants[winner] = baseline
        if winner not in variants:
            raise ValueError(f"frozen dev winner unavailable: {winner}")
        output = {
            "split": "eval", "n": len(rows), "frozen_dev_winner": winner,
            "norm_units_sha256": state.get("norm_units_sha256"),
            "cross_encoder": {"model": CE_MODEL, "precision": "fp32", "max_length": args.max_length},
            "cards_fingerprint": state["cards_fingerprint"],
            "baseline": metrics(rows, baseline, baseline),
            "winner": metrics(rows, variants[winner], baseline),
            "case_hits": [
                {"case_id": row["case_id"], "baseline": hit_at_k(row["gold_norms"], baseline[i]),
                 "winner": hit_at_k(row["gold_norms"], variants[winner][i])}
                for i, row in enumerate(rows)
            ],
        }
        save_json(args.out, output)
        print(f"frozen eval: baseline {output['baseline']['hit_count']}/{len(rows)}, winner {output['winner']['hit_count']}/{len(rows)}", flush=True)
        return
    results = {label: metrics(rows, ranks, baseline) for label, ranks in variants.items()}
    def estimated_latency(label: str) -> float:
        """Measured new ranking time; old baseline CE uses its published FP32 estimate."""
        if label.startswith("rrf.baseline+"):
            inner = label[len("rrf.baseline+"):].rsplit(".", 1)[0]
            return 35_700.0 + estimated_latency(inner)
        if label.startswith("rrf."):
            method = label.split(".")[1]
            parts = [f"structural.{method}", f"summary.{method}"]
        else:
            method = label.split(".")[1]
            parts = [label]
        values = []
        for row in rows:
            if method == "ce":
                value = sum(ce["cases"][row["case_id"]][part.split(".")[0]]["latency_ms"] for part in parts)
                if any(part.startswith("summary.") for part in parts):
                    value += ce["cases"][row["case_id"]]["summary_facets"]["latency_ms"]
            else:
                value = sum(row["timings_ms"][part] for part in parts)
                if method == "dense":
                    value += row["query_encoding_ms"]
            values.append(value)
        return round(sum(values) / len(values), 1)

    for label in results:
        results[label]["mean_ranking_ms"] = estimated_latency(label)
    best_new = max(results, key=lambda label: (
        results[label]["hit_count"], results[label]["article_r_at10"],
        results[label]["all_article_at10"], -results[label]["mean_ranking_ms"], label,
    ))
    variants["locked_baseline"] = baseline
    results["locked_baseline"] = metrics(rows, baseline, baseline)
    results["locked_baseline"]["mean_ranking_ms"] = 35_700.0
    for weights in ((1, 1), (2, 1), (1, 2)):
        label = f"rrf.baseline+{best_new}.{weights[0]}:{weights[1]}"
        variants[label] = [
            article_rrf([row["baseline"], variants[best_new][i]], weights=weights, k=30, limit=84)
            for i, row in enumerate(rows)
        ]
        results[label] = metrics(rows, variants[label], baseline)
        results[label]["mean_ranking_ms"] = estimated_latency(label)
    winner = max(results, key=lambda label: (
        results[label]["hit_count"], results[label]["article_r_at10"],
        results[label]["all_article_at10"], -results[label]["mean_ranking_ms"], label,
    ))
    complementarity = {}
    for method in ("bm25", "dense", "ce"):
        buckets = {name: [] for name in ("both", "structural_only", "summary_only", "neither")}
        for i, row in enumerate(rows):
            structural_hit = hit_at_k(row["gold_norms"], variants[f"structural.{method}"][i])
            summary_hit = hit_at_k(row["gold_norms"], variants[f"summary.{method}"][i])
            category = (
                "both" if structural_hit and summary_hit else
                "structural_only" if structural_hit else
                "summary_only" if summary_hit else "neither"
            )
            buckets[category].append(row["case_id"])
        complementarity[method] = {name: {"count": len(ids), "case_ids": ids} for name, ids in buckets.items()}
    fusion_misses = {}
    for method in ("bm25", "dense", "ce"):
        for weights in ((1, 1), (2, 1), (1, 2)):
            label = f"rrf.{method}.{weights[0]}:{weights[1]}"
            fusion_misses[label] = fusion_miss_analysis(
                rows, variants[f"structural.{method}"], variants[f"summary.{method}"], variants[label],
            )
    baseline_vs_best_new = {"both": [], "baseline_only": [], "best_new_only": [], "neither": []}
    for i, row in enumerate(rows):
        baseline_hit = hit_at_k(row["gold_norms"], baseline[i])
        new_hit = hit_at_k(row["gold_norms"], variants[best_new][i])
        bucket = (
            "both" if baseline_hit and new_hit else
            "baseline_only" if baseline_hit else
            "best_new_only" if new_hit else "neither"
        )
        baseline_vs_best_new[bucket].append(row["case_id"])
    misses = []
    for i, row in enumerate(rows):
        gold = {article_key(norm) for norm in row["gold_norms"]}
        if gold.intersection(variants[winner][i][:K]):
            continue
        rankings = by_case[row["case_id"]]
        component_hits = {label: bool(gold.intersection(ranking[:K])) for label, ranking in rankings.items()}
        if winner.startswith("rrf.baseline+"):
            input_hits = [
                bool(gold.intersection(row["baseline"][:K])),
                bool(gold.intersection(variants[best_new][i][:K])),
            ]
        elif winner.startswith("rrf."):
            method = winner.split(".")[1]
            input_hits = [component_hits[f"structural.{method}"], component_hits[f"summary.{method}"]]
        elif winner == "locked_baseline":
            input_hits = [bool(gold.intersection(row["baseline"][:K]))]
        else:
            input_hits = [component_hits[winner]]
        reason = (
            "fusion_displaced" if winner.startswith("rrf.") and any(input_hits) else
            "other_representation_or_method_only" if any(component_hits.values()) else
            "both_representations_missed"
        )
        misses.append({
            "case_id": row["case_id"], "gold_articles": sorted(gold),
            "winner_top10": variants[winner][i][:K], "component_hits": component_hits,
            "reason": reason,
        })
    output = {
        "split": state["split"], "n": len(rows), "baseline": metrics(rows, baseline, baseline),
        "norm_units_sha256": state.get("norm_units_sha256"),
        "cross_encoder": {"model": CE_MODEL, "precision": "fp32", "max_length": args.max_length},
        "cards_fingerprint": state["cards_fingerprint"], "card_counts": state["card_counts"],
        "results": results, "best_new": best_new, "winner": winner,
        "winner_ranks": {row["case_id"]: variants[winner][i][:K] for i, row in enumerate(rows)},
        "complementarity": complementarity,
        "fusion_misses": fusion_misses,
        "baseline_vs_best_new": {name: {"count": len(ids), "case_ids": ids} for name, ids in baseline_vs_best_new.items()},
        "misses": misses,
    }
    save_json(args.out, output)
    print(f"best new: {best_new} {results[best_new]['hit_count']}/{len(rows)}", flush=True)
    print(f"winner: {winner} {results[winner]['hit_count']}/{len(rows)}", flush=True)
    print(f"misses={len(misses)} saved={args.out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "ce", "report"])
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    parser.add_argument("--edition-dir", type=Path, default=ROOT / "data/law/2026-08-04")
    parser.add_argument("--cases-dir", type=Path, default=ROOT / "evals/cases")
    parser.add_argument("--summaries", type=Path, default=ROOT / "data/analysis/article_summaries_deepseek.jsonl")
    parser.add_argument("--baseline-cache", type=Path, default=ROOT / "data/analysis/wide_article_rerank_scores_fp32.json")
    parser.add_argument("--ce-model", type=Path, default=ROOT / "data/analysis/models/bge-reranker-v2-m3-en-ru-pytorch")
    parser.add_argument("--dense-model", type=Path, default=ROOT / "data/analysis/models/bge-m3-russian-legal")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--ce-cache", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--frozen-result", type=Path, default=ROOT / "data/analysis/article_first_dev_results.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()
    args.state = args.state or ROOT / f"data/analysis/article_first_{args.split}_state.json"
    args.ce_cache = args.ce_cache or ROOT / f"data/analysis/article_first_{args.split}_ce_scores_m{args.max_length}.json"
    args.out = args.out or ROOT / f"data/analysis/article_first_{args.split}_results.json"
    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "ce":
        score_ce(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
