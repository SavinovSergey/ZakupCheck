#!/usr/bin/env python3
"""Rerun the selected article-level RRF from processed queries and law cards.

No cross-encoder and no complaint/notice source files are needed. The prepared
query JSONL and article summaries are separate data artifacts, not in Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import card_chunks, cards_fingerprint, rank_cards  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article23_cards import article23_variants  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.eval_article7_thematic_cards import thematic_article7_cards  # noqa: E402
from scripts.eval_article7_verbatim import method_rankings  # noqa: E402
from scripts.run_article_condition_eval import load_cards  # noqa: E402
from scripts.replay_article_rrf import DEFAULT_SNAPSHOT, METHODS, metrics  # noqa: E402

EXPECTED_CORPUS = "c8287339c1139fda5853322658c3909121f3b7dbd14aff99c49146ab71a610df"
EXPECTED_CARDS = "e598807f50f99e8ee95f3b08bc50443a545442d509134667591ed4a991b3f5f8"
EXPECTED_QUERIES = "1c0a70d71a732e0d84e9cb9601d73ca6020ef1a6514dbb0884d6b0ca8d6daf89"
EXPECTED_SUMMARIES = "d0fca983b02b01a1207da3dc0be012462d93e3bed8efa514d1ec099377519749"
LOCAL_DENSE_MODEL = ROOT / "data/analysis/models/bge-m3-russian-legal"
QUERY_MAX_TOKENS = 8192
QUERY_WINDOW_OVERLAP = 256
QUERY_VIEWS = ("blind", "raw", "blind_argument_only")


def query_token_count(tokenizer, text: str) -> int:
    return len(tokenizer(DENSE_QUERY_PREFIX + text, truncation=False,
                         verbose=False)["input_ids"])


def query_text(row: dict, view: str) -> str:
    if view == "blind_argument_only":
        argument, separator, claim = row["blind_query"].partition("\nОспариваемое условие:")
        if not separator or not claim.strip():
            raise ValueError(f"missing claim boundary: {row['case_id']}")
        return argument
    return row[f"{view}_query"]


def dense_query_windows(query: str, tokenizer, *, max_tokens: int = QUERY_MAX_TOKENS,
                        overlap: int = QUERY_WINDOW_OVERLAP) -> list[str]:
    """Cover a complete long argument with overlapping query views.

    The contested claim, when present, is repeated in every view. Short
    queries remain byte-for-byte unchanged.
    """
    if query_token_count(tokenizer, query) <= max_tokens:
        return [query]
    argument, separator, claim = query.partition("\nОспариваемое условие:")
    lead = "Довод участника: "
    if not argument.startswith(lead) or (separator and not claim.strip()):
        raise ValueError("long query has no argument boundary")
    argument = argument[len(lead):]
    suffix = separator + claim
    fixed = query_token_count(tokenizer, lead + suffix)
    capacity = max_tokens - fixed - 32
    if capacity <= overlap:
        raise ValueError("claim leaves no room for an argument window")
    offsets = tokenizer(argument, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)["offset_mapping"]
    if not offsets:
        raise ValueError("empty argument")
    windows = []
    start = 0
    while start < len(offsets):
        end = min(start + capacity, len(offsets))
        while True:
            left = 0 if start == 0 else offsets[start][0]
            right = len(argument) if end == len(offsets) else offsets[end - 1][1]
            window = lead + argument[left:right] + suffix
            if query_token_count(tokenizer, window) <= max_tokens:
                break
            end -= 32
            if end <= start:
                raise ValueError("could not fit argument window")
        windows.append(window)
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)
    return windows


def build_representations(edition_dir: Path, summaries: Path) -> tuple[list, list, list]:
    cards = load_cards(edition_dir, summaries)
    units = [NormUnit.model_validate_json(line) for line in
             (edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    article7 = next(unit for unit in units if unit.level == "article" and unit.article == "7" and not unit.is_repealed)
    article23 = next(unit for unit in units if unit.level == "article" and unit.article == "23" and not unit.is_repealed)
    sectioned = replacement_cards(cards["summary"], units, max_chars=1500)
    with_f1 = thematic_article7_cards(sectioned, article7)[:len(sectioned) + 1]
    variants, _ = article23_variants(with_f1, article23)
    lexical = variants["verbatim"]
    dense = variants["verbatim_facet"]
    if cards_fingerprint(dense) != EXPECTED_CARDS:
        raise ValueError("article representations differ from frozen dev experiment")
    return cards["structural"], lexical, dense


def load_queries(path: Path, max_cases: int | None, *, split: str = "dev") -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split not in {"dev", "holdout"}:
        raise ValueError("split must be dev or holdout")
    expected = {"dev": 139, "holdout": 50}
    if len(rows) != 189 or {row["split"] for row in rows} != set(expected):
        raise ValueError("expected complete 189-case query file")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate case IDs")
    if any(sum(row["split"] == label for row in rows) != count for label, count in expected.items()):
        raise ValueError("split sizes differ from frozen dataset")
    groups = {label: {row["case_group_id"] for row in rows if row["split"] == label} for label in expected}
    if len(groups["dev"]) != 128 or len(groups["holdout"]) != 49 or groups["dev"] & groups["holdout"]:
        raise ValueError("case groups overlap or differ from frozen split")
    selected = sorted((row for row in rows if row["split"] == split), key=lambda row: row["case_id"])
    if any(not row.get("gold_articles") or not row.get("case_group_id") or
           not row.get("blind_query") or not row.get("raw_query") for row in selected):
        raise ValueError("incomplete processed query record")
    return selected[:max_cases] if max_cases else selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ROOT / "data/analysis/article_condition_queries.jsonl")
    parser.add_argument("--summaries", type=Path, default=ROOT / "data/analysis/article_summaries_deepseek.jsonl")
    parser.add_argument("--edition-dir", type=Path, default=ROOT / "data/law/2026-08-04-frozen")
    parser.add_argument("--dense-model", default=str(LOCAL_DENSE_MODEL if LOCAL_DENSE_MODEL.exists()
                                                      else DENSE_MODEL))
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev",
                        help="holdout is a one-shot evaluation of the frozen dev configuration")
    parser.add_argument("--views", nargs="+", choices=QUERY_VIEWS, default=("blind", "raw"),
                        help="query views to evaluate; argument-only is for dev ablation")
    parser.add_argument("--max-cases", type=int, help="Smoke test on first N dev cases; not a reported metric")
    parser.add_argument("--verify-trace", type=Path, help="Optional local historical trace to compare rankings")
    parser.add_argument("--verify-snapshot", nargs="?", type=Path, const=DEFAULT_SNAPSHOT,
                        help="Compare pseudonymous dev rankings with public snapshot")
    parser.add_argument("--out", type=Path, help="Optional gitignored detailed result JSON")
    args = parser.parse_args()
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    if args.split == "holdout" and (args.max_cases or args.verify_trace or args.verify_snapshot):
        parser.error("holdout requires the full frozen run without dev trace/snapshot checks")
    if args.split == "holdout" and tuple(args.views) != ("blind", "raw"):
        parser.error("holdout only supports the frozen blind/raw views")
    if (args.verify_trace or args.verify_snapshot) and "blind_argument_only" in args.views:
        parser.error("historical traces do not contain the argument-only view")
    if args.split == "holdout" and args.out is None:
        parser.error("holdout requires --out under gitignored data/analysis/")
    if args.out:
        analysis_dir = (ROOT / "data/analysis").resolve()
        if not args.out.resolve().is_relative_to(analysis_dir):
            raise ValueError("detailed rankings may only be saved under gitignored data/analysis/")
        if args.split == "holdout" and args.out.exists():
            raise FileExistsError(f"holdout trace already exists: {args.out}")
    digest = hashlib.sha256((args.edition_dir / "norm_units.jsonl").read_bytes()).hexdigest()
    if digest != EXPECTED_CORPUS:
        raise ValueError(f"law corpus SHA-256 mismatch: {digest}")
    if args.split == "holdout":
        for name, path, expected in (("queries", args.queries, EXPECTED_QUERIES),
                                     ("summaries", args.summaries, EXPECTED_SUMMARIES)):
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"{name} SHA-256 differs from frozen dev input: {actual}")
    rows = load_queries(args.queries, args.max_cases, split=args.split)
    structural, lexical, dense = build_representations(args.edition_dir, args.summaries)
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    started = time.perf_counter()
    vectors = normalize(encoder.encode([card.text for card in dense], prefix=""))
    # Article cards retain their frozen 512-token representation. Complaint
    # arguments are now complete and must use the model's full query window.
    tokenizer = encoder.model.tokenizer
    query_lengths = [query_token_count(tokenizer, query_text(row, variant))
        for row in rows for variant in args.views]
    encoder.model.max_seq_length = QUERY_MAX_TOKENS
    encoder.max_tokens = QUERY_MAX_TOKENS
    structural_bm25 = Bm25Index(card_chunks(structural, "2026-08-04"))
    lexical_bm25 = Bm25Index(card_chunks(lexical, "2026-08-04"))
    card_build_s = time.perf_counter() - started
    trace = json.loads(args.verify_trace.read_text(encoding="utf-8")) if args.verify_trace else None
    snapshot = json.loads(args.verify_snapshot.read_text(encoding="utf-8")) if args.verify_snapshot else None
    snapshot_by_id = {case["id"]: case for case in snapshot["cases"]} if snapshot else {}
    if snapshot is not None and (snapshot.get("split") != "dev" or len(snapshot_by_id) != 139):
        raise ValueError("expected complete public dev snapshot")
    output = {"corpus_sha256": digest, "cards_sha256": EXPECTED_CARDS,
              "queries_sha256": hashlib.sha256(args.queries.read_bytes()).hexdigest(),
              "summaries_sha256": hashlib.sha256(args.summaries.read_bytes()).hexdigest(),
              "model": str(args.dense_model),
              "query_max_tokens": QUERY_MAX_TOKENS, "query_window_overlap": QUERY_WINDOW_OVERLAP,
              "longest_query_tokens": max(query_lengths), "views": list(args.views),
              "split": args.split, "partial": args.max_cases is not None, "card_build_s": card_build_s, "cases": []}
    for row in rows:
        if snapshot is not None and sorted(snapshot_by_id[row["case_id"]]["gold"]) != sorted(row["gold_articles"]):
            raise ValueError(f"gold mismatch: {row['case_id']}")
        case = {"case_id": row["case_id"], "case_group_id": row["case_group_id"],
                "gold_articles": row["gold_articles"], "rankings": {}}
        for variant in args.views:
            query = query_text(row, variant)
            started = time.perf_counter()
            windows = dense_query_windows(query, tokenizer)
            window_vectors = normalize(encoder.encode(windows, prefix=DENSE_QUERY_PREFIX))
            tokens = tokenize(query)
            dense_scores = (vectors @ window_vectors.T).max(axis=1)
            dense_rank = rank_cards(dense, dense_scores)
            lexical_rank = rank_cards(lexical, lexical_bm25._bm25.get_scores(tokens))
            structural_rank = rank_cards(structural, structural_bm25._bm25.get_scores(tokens))
            rankings = {method: result[:10] for method, result in
                        method_rankings(dense_rank, lexical_rank, structural_rank).items()}
            if trace is not None:
                expected = trace["rankings"][f"{row['case_id']}:{variant}"]["verbatim_facet_dense"]
                if any(rankings[method] != expected[method][:10] for method in METHODS):
                    raise ValueError(f"ranking mismatch: {row['case_id']}:{variant}")
            if snapshot is not None:
                expected = snapshot_by_id[row["case_id"]][variant]
                if rankings != expected:
                    raise ValueError(f"snapshot ranking mismatch: {row['case_id']}:{variant}")
            case["rankings"][variant] = rankings
            case.setdefault("query_windows", {})[variant] = len(windows)
            case.setdefault("latency_ms", {})[variant] = round((time.perf_counter() - started) * 1000, 1)
        output["cases"].append(case)
        print(f"scored {len(output['cases'])}/{len(rows)}", flush=True)
    for variant in args.views:
        for method in METHODS:
            scored = [metrics(case["gold_articles"], case["rankings"][variant][method], 10)
                      for case in output["cases"]]
            print(f"{variant} {method}: Hit@10 {sum(x[0] for x in scored):.0f}/{len(scored)}, "
                  f"Recall@10 {sum(x[1] for x in scored)/len(scored):.3f}, "
                  f"NDCG@10 {sum(x[2] for x in scored)/len(scored):.3f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
