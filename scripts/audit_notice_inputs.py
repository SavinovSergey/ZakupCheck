#!/usr/bin/env python3
"""Check every local benchmark input against its complaint and notice sources."""

from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
NOTICES = ROOT / "data/raw/notices"
sys.path.insert(0, str(ROOT / "src"))
from index.article_condition import blind_argument, render_query  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def source_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def audit(*, check_encoder_window: bool) -> dict:
    cases = read_jsonl(ANALYSIS / "simple_scenario_combined.jsonl")
    queries = read_jsonl(ANALYSIS / "article_condition_queries.jsonl")
    reviews = read_jsonl(ANALYSIS / "article_condition_full_argument_review.jsonl")
    if len(cases) != 189 or len(queries) != 189:
        raise ValueError("benchmark must contain 189 cases and queries")
    by_query = {row["case_id"]: row for row in queries}
    by_review = {row["case_id"]: row for row in reviews}
    if len(by_query) != 189 or set(by_query) != {row["case_id"] for row in cases}:
        raise ValueError("query IDs do not match combined cases")
    if len(reviews) != 189 or len(by_review) != 189 or set(by_review) != set(by_query):
        raise ValueError("full argument review IDs do not match query IDs")
    originals = {row["case_id"]: row for row in read_jsonl(
        ANALYSIS / "document_condition_subset.jsonl")}

    tokenizer = None
    if check_encoder_window:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            ANALYSIS / "models/bge-m3-russian-legal", local_files_only=True
        )
    counts: Counter[str] = Counter()
    longest = ("", 0)
    root = NOTICES.resolve(strict=True)
    for case in cases:
        case_id = case["case_id"]
        query = by_query[case_id]
        if case["split"] != query["split"]:
            raise ValueError(f"split mismatch: {case_id}")
        counts[case["split"]] += 1
        claims: list[tuple[str, int, str]] = []
        reference = [case.get("input", {}).get("notice_fragment"),
                     *case.get("input", {}).get("notice_context_fragments", [])]
        reference_by_id = {f["fragment_id"]: f for f in reference if f}
        if case["source_cohort"] == "original_verified":
            reference_by_id = {
                f.get("fragment_id") or f"fragment_{index}": f
                for index, f in enumerate(originals[case_id]["fragments"], 1)
            }
        for fragment in case["pipeline_request"]["fragments"]:
            path = (root / fragment["path"]).resolve(strict=True)
            if not path.is_relative_to(root) or case["procurement_id"] not in path.parts:
                raise ValueError(f"wrong notice directory: {case_id}")
            source = source_text(path)
            start, end = fragment["char_start"], fragment["char_end"]
            if not 0 <= start < end <= len(source):
                raise ValueError(f"invalid notice span: {case_id}")
            text = source[start:end]
            spec = reference_by_id.get(fragment["fragment_id"])
            if spec is not None and (spec["quote"] != text or
                    spec["source_sha256"] != hashlib.sha256(source.encode()).hexdigest()):
                raise ValueError(f"notice quote/hash mismatch: {case_id}")
            if spec is None:
                raise ValueError(f"missing notice reference: {case_id}")
            counts["fragment_" + fragment["role"]] += 1
            if fragment["role"] == "claim":
                claims.append((str(path), start, text))
        if not claims:
            raise ValueError(f"no claim: {case_id}")
        complaint = query["source"]
        review = by_review[case_id]
        if (query["status"] != "source_verified_span"
                or query.get("selection_rule") != review["selection_rule"]
                or Path(complaint["path"]).resolve() != Path(review["path"]).resolve()
                or (complaint["source_sha256"], complaint["char_start"],
                    complaint["char_end"]) != (review["source_sha256"],
                                               review["char_start"], review["char_end"])):
            raise ValueError(f"full argument review mismatch: {case_id}")
        complaint_path = Path(complaint["path"]).resolve(strict=True)
        if not complaint_path.is_relative_to((ROOT / "data/raw/fas").resolve(strict=True)):
            raise ValueError(f"complaint outside FAS source tree: {case_id}")
        if complaint_path.name.casefold().startswith("реш"):
            raise ValueError(f"decision used as complaint: {case_id}")
        source = source_text(Path(complaint["path"]))
        start, end = complaint["char_start"], complaint["char_end"]
        if (source[start:end] != complaint["quote"] or query["raw"] != complaint["quote"]
                or hashlib.sha256(source.encode()).hexdigest() != complaint["source_sha256"]):
            raise ValueError(f"complaint quote/hash mismatch: {case_id}")
        ordered = [text for _, _, text in sorted(claims)]
        raw_query, raw_cut = render_query(query["raw"], ordered)
        blind = blind_argument(query["raw"])
        blind_query, blind_cut = render_query(blind, ordered)
        if (query["blind"], query["raw_query"], query["blind_query"],
                query["raw_truncated"], query["blind_truncated"]) != (
                blind, raw_query, blind_query, raw_cut, blind_cut):
            raise ValueError(f"stale or clipped query: {case_id}")
        if tokenizer is not None:
            prefixed = "Represent this sentence for searching relevant passages: " + blind_query
            length = len(tokenizer(prefixed, truncation=False, verbose=False)["input_ids"])
            if length > longest[1]:
                longest = (case_id, length)
            if length > 512:
                counts["over_512"] += 1
            if length > 8192:
                counts["over_8192"] += 1
    if counts["dev"] != 139 or counts["holdout"] != 50:
        raise ValueError("benchmark split changed")
    return {"cases": 189, "split": {"dev": 139, "holdout": 50},
            "fragments": {"claim": counts["fragment_claim"],
                          "context": counts["fragment_context"]},
            "encoder_over_512": counts["over_512"] if tokenizer else None,
            "encoder_over_8192": counts["over_8192"] if tokenizer else None,
            "longest_encoder_query": longest if tokenizer else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-encoder-window", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(check_encoder_window=args.check_encoder_window), ensure_ascii=False))
