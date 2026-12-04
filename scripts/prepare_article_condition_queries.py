#!/usr/bin/env python3
"""Locate verbatim complaint arguments and audit paired raw/blind queries.

Unanchored matches are suggestions only. They become eligible only after an
explicit local review file records the selected source span and source hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import (  # noqa: E402
    blind_argument, citation_group, lexical_overlap, render_query,
)

ANALYSIS = ROOT / "data/analysis"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def suggested_span(source: str, summary: str, anchor: dict | None) -> tuple[int, int, float]:
    if anchor:
        start, end = anchor["anchor_char_start"], anchor["anchor_char_end"]
        if source[start:end] != anchor["anchor_quote"] or sha(source) != anchor["source_sha256"]:
            raise ValueError("complaint anchor or source hash changed")
        left, right = max(0, start - 350), min(len(source), end + 550)
        return left, right, 1.0
    if not source.strip():
        raise ValueError("empty complaint text")
    width, stride = 900, 225
    starts = list(range(0, max(1, len(source) - width + 1), stride))
    starts.append(max(0, len(source) - width))
    candidates = [(start, min(len(source), start + width)) for start in sorted(set(starts))]
    scored = [(lexical_overlap(summary, source[start:end]), start, end) for start, end in candidates]
    score, start, end = max(scored, key=lambda item: (item[0], -item[1]))
    return start, end, score


def align_word_boundaries(source: str, start: int, end: int) -> tuple[int, int]:
    """Keep an exact source slice, but never begin or end inside a word."""
    if not 0 <= start < end <= len(source):
        raise ValueError("source span is out of bounds")
    while start > 0 and source[start - 1].isalnum() and source[start].isalnum():
        start -= 1
    while end < len(source) and source[end - 1].isalnum() and source[end].isalnum():
        end += 1
    return start, end


def claim_texts(request: dict) -> list[str]:
    claims = []
    for fragment in request["fragments"]:
        if fragment["role"] != "claim":
            continue
        path = Path(fragment["path"])
        if not path.is_absolute():
            path = ROOT / "data/raw/notices" / path
        source = path.read_text(encoding="utf-8")
        start, end = fragment["char_start"], fragment["char_end"]
        if not 0 <= start < end <= len(source):
            raise ValueError(f"invalid claim span: {path}")
        claims.append((str(path), start, source[start:end]))
    return [text for _, _, text in sorted(claims)]


def build_rows(combined: list[dict], review: dict[str, dict], source_rows: dict[str, dict],
               adjudicated: dict[str, dict] | None = None) -> list[dict]:
    adjudicated = adjudicated or {}
    result = []
    for row in combined:
        case_id = row["case_id"]
        claims = claim_texts(row["pipeline_request"])
        if not claims:
            raise ValueError(f"{case_id}: no contested claim")
        expected_claim = row.get("input", {}).get("notice_fragment")
        if expected_claim:
            notice_path = Path(expected_claim["path"])
            if not notice_path.is_absolute():
                notice_path = ROOT / "data/raw/notices" / notice_path
            notice_text = notice_path.read_text(encoding="utf-8")
            if (expected_claim["quote"] not in claims
                    or sha(notice_text) != expected_claim["source_sha256"]):
                raise ValueError(f"{case_id}: contested notice source changed")
        if row["source_cohort"] == "original_verified":
            original = json.loads(Path(row["provenance"]["old_case_path"]).read_text(encoding="utf-8"))
            span = original["complaint_argument_source"]
            if not span or original["complaint_argument_raw"] != span["quote"]:
                raise ValueError(f"{case_id}: old raw not source verified")
            source_path = ROOT / span["path"]
            source = source_path.read_text(encoding="utf-8")
            start, end = span["char_start"], span["char_end"]
            if source[start:end] != span["quote"]:
                raise ValueError(f"{case_id}: old source span changed")
            status, similarity = "verified_original", 1.0
        else:
            source_row = source_rows[case_id]
            source_path = Path(source_row["complaint_source"])
            source = source_path.read_text(encoding="utf-8")
            anchor = source_row.get("argument_provenance")
            if not anchor:
                prior = adjudicated.get(case_id, {})
                span = prior.get("complaint_argument_source_span")
                if span:
                    anchor = {"anchor_char_start": span["char_start"],
                              "anchor_char_end": span["char_end"], "anchor_quote": span["quote"],
                              "source_sha256": prior["complaint_source_sha256"]}
            start, end, similarity = suggested_span(source, row["input"]["complaint_argument"], anchor)
            status = "verified_anchor" if anchor else "needs_manual_review"
        if case_id in review:
            choice = review[case_id]
            if choice.get("path"):
                candidate = Path(choice["path"]).resolve(strict=True)
                complaint_root = (ROOT / "data/raw/fas").resolve(strict=True)
                if not candidate.is_relative_to(complaint_root):
                    raise ValueError(f"{case_id}: reviewed source outside raw complaints")
                source_path = candidate
                source = source_path.read_text(encoding="utf-8")
            if choice["source_sha256"] != sha(source):
                raise ValueError(f"{case_id}: stale reviewed source")
            start = choice.get("char_start", start)
            end = choice.get("char_end", end)
            if not 0 <= start < end <= len(source):
                raise ValueError(f"{case_id}: reviewed span outside source")
            status = "source_verified_span" if choice.get("selection_rule") else "verified_manual"
        start, end = align_word_boundaries(source, start, end)
        raw = source[start:end]
        blind = blind_argument(raw)
        if not raw.strip() or not blind.strip() or not 0 <= start < end <= len(source):
            raise ValueError(f"{case_id}: invalid raw/blind span")
        group, mixed, refs = citation_group(raw, row["target"]["gold_articles"])
        raw_query, raw_cut = render_query(raw, claims)
        blind_query, blind_cut = render_query(blind, claims)
        visible_argument = raw_query.split("\nОспариваемое условие:", 1)[0]
        visible_refs = citation_group(visible_argument, row["target"]["gold_articles"])[2]
        result.append({
            "case_id": case_id, "case_group_id": row["case_group_id"], "split": row["split"],
            "source_cohort": row["source_cohort"], "edition_id": row["pipeline_request"]["edition_id"],
            "status": status, "source": {"path": str(source_path), "source_sha256": sha(source),
                                         "char_start": start, "char_end": end, "quote": raw},
            "argument_summary": row.get("input", {}).get("complaint_argument"),
            "source_similarity_hint": round(similarity, 3),
            "selection_rule": review.get(case_id, {}).get("selection_rule"),
            "citation_group": group, "mixed_refs": mixed, "article_refs": refs,
            "visible_article_refs": visible_refs,
            "gold_articles": row["target"]["gold_articles"],
            "raw": raw, "blind": blind, "raw_query": raw_query, "blind_query": blind_query,
            "raw_truncated": raw_cut, "blind_truncated": blind_cut,
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path, default=ANALYSIS / "simple_scenario_combined.jsonl")
    parser.add_argument("--source-review", type=Path, default=ANALYSIS / "simple_article_review.jsonl")
    parser.add_argument("--adjudication", type=Path, default=ANALYSIS / "argument_norm_adjudication_batch2.jsonl")
    parser.add_argument("--manual-review", type=Path,
                        default=ANALYSIS / "article_condition_full_argument_review.jsonl")
    parser.add_argument("--output", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    args = parser.parse_args()
    combined = read_jsonl(args.combined)
    source_rows = {row["complaint_number"]: row for row in read_jsonl(args.source_review)}
    adjudicated = {row["complaint_number"]: row for row in read_jsonl(args.adjudication)}
    if not args.manual_review.exists():
        raise FileNotFoundError(
            f"full argument review is missing: {args.manual_review}; "
            "run scripts/materialize_full_complaint_arguments.py first"
        )
    review_rows = read_jsonl(args.manual_review)
    reviews = {row["case_id"]: row for row in review_rows}
    if len(reviews) != len(review_rows) or set(reviews) - {row["case_id"] for row in combined}:
        raise ValueError("manual review contains duplicate or unknown case IDs")
    if len(combined) != 189 or {row["split"] for row in combined} != {"dev", "holdout"}:
        raise ValueError("combined split changed")
    if args.manual_review.name == "article_condition_full_argument_review.jsonl" and (
            len(review_rows) != len(combined)
            or set(reviews) != {row["case_id"] for row in combined}):
        raise ValueError("full argument review must cover every case")
    rows = build_rows(combined, reviews, source_rows, adjudicated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Full OCR arguments can contain Unicode line-separator characters.
    # Escape them so readers using splitlines() still see one JSON object per line.
    args.output.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows), encoding="utf-8")
    from collections import Counter
    print(json.dumps({"rows": len(rows), "status": dict(Counter(row["status"] for row in rows)),
                      "split": dict(Counter(row["split"] for row in rows))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
