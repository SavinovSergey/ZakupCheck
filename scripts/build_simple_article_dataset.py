#!/usr/bin/env python3
"""Build a local, group-split article-level benchmark from the reviewed ledger.

The output contains source texts and gold labels, so it stays in gitignored
data/analysis/. Only semantically verified notice locators become model input.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
SPLIT_VERSION = "simple-article-v1"
NOTICE_DATE = re.compile(r"Размещено\s+(\d{2}\.\d{2}\.\d{4})")


def split_for_group(group_id: str) -> str:
    digest = hashlib.sha256(f"{SPLIT_VERSION}\0{group_id}".encode()).digest()
    return "dev" if int.from_bytes(digest[:8], "big") < (1 << 64) * 4 // 5 else "holdout"


def fragment_status(row: dict) -> str:
    fragment = row.get("notice_fragment")
    if not fragment:
        return "absent"
    if fragment.get("review_status") == "search_candidate_not_verified":
        return "candidate_only"
    return "verified_locator"


def verify_fragment(fragment: dict, root: Path) -> Path:
    path = Path(fragment["path"])
    path = path if path.is_absolute() else root / path
    path = path.resolve(strict=True)
    if not path.is_relative_to(root.resolve(strict=True)):
        raise ValueError(f"notice source outside root: {path}")
    text = path.read_text(encoding="utf-8")
    start, end = fragment["char_start"], fragment["char_end"]
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(text):
        raise ValueError(f"invalid notice span: {path}")
    if text[start:end] != fragment["quote"]:
        raise ValueError(f"notice span changed: {path}")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != fragment["source_sha256"]:
        raise ValueError(f"notice source hash changed: {path}")
    return path


def canonical_fragment(fragment: dict, documents_root: Path, fragment_id: str, role: str) -> dict:
    path = verify_fragment(fragment, documents_root)
    return {
        **fragment,
        "path": str(path.relative_to(documents_root.resolve(strict=True))),
        "fragment_id": fragment.get("fragment_id") or fragment_id,
        "role": fragment.get("role") or role,
    }


def build_dataset(rows: list[dict], documents_root: Path) -> list[dict]:
    result = []
    seen = set()
    for row in rows:
        if row.get("article_status") != "confirmed_article":
            continue
        case_id = row["complaint_number"]
        if case_id in seen:
            raise ValueError(f"duplicate complaint: {case_id}")
        seen.add(case_id)
        group = row["case_group_id"]
        articles = row["gold_articles"]
        if (not group or not row.get("complaint_argument") or not articles
                or not row.get("gold_norms") or not row.get("linked_decision_path")):
            raise ValueError(f"incomplete confirmed row: {case_id}")
        if not {norm["article"] for norm in row.get("gold_norms", [])}.issubset(articles):
            raise ValueError(f"norm outside article labels: {case_id}")
        status = fragment_status(row)
        fragment = row.get("notice_fragment")
        if fragment:
            if status == "verified_locator":
                fragment = canonical_fragment(fragment, documents_root, "claim_1", "claim")
            else:
                verify_fragment(fragment, documents_root)
        context = [
            canonical_fragment(item, documents_root, f"context_{index}", "context")
            for index, item in enumerate(row.get("notice_additional_fragments", []), 1)
        ] if status == "verified_locator" else []
        if len({item["fragment_id"] for item in ([fragment] if status == "verified_locator" else []) + context}) != (1 if status == "verified_locator" else 0) + len(context):
            raise ValueError(f"duplicate fragment ids: {case_id}")
        result.append({
            "case_id": case_id,
            "case_group_id": group,
            "procurement_id": row["procurement_id"],
            "split": split_for_group(group),
            "fragment_status": status,
            "input": {
                "complaint_argument": row["complaint_argument"],
                "notice_fragment": fragment if status == "verified_locator" else None,
                "notice_context_fragments": context,
            },
            "target": {
                "gold_articles": articles,
                "gold_norms": row.get("gold_norms", []),
            },
            "provenance": {
                "source_batch": row["source_batch"],
                "complaint_source": row.get("complaint_source"),
                "decision_path": row["linked_decision_path"],
                **({"fas_exact_norms": row["fas_exact_norms"]} if row.get("fas_exact_norms") else {}),
            },
        })
    return sorted(result, key=lambda row: row["case_id"])


def add_corpus_audit(dataset: list[dict], documents_root: Path, edition_dir: Path) -> None:
    """Annotate source-date compatibility and exact locator availability, without guessing."""
    edition = json.loads((edition_dir / "edition.json").read_text(encoding="utf-8"))
    edition_id = edition["edition_id"]
    effective_from = edition["effective_from"]
    units = {
        (unit["article"], unit.get("part"), unit.get("point")): unit
        for line in (edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines()
        if (unit := json.loads(line))
    }
    for row in dataset:
        common = documents_root / row["procurement_id"] / "text/notice_common.txt"
        common_text = common.read_text(encoding="utf-8")
        match = NOTICE_DATE.search(common_text)
        if not match:
            raise ValueError(f"publication date not found: {common}")
        notice_date = datetime.strptime(match.group(1), "%d.%m.%Y").date().isoformat()
        date_status = ("before_corpus_effective_from" if notice_date < effective_from
                       else "on_or_after_corpus_effective_from_unverified")
        resolutions = []
        for norm in row["target"]["gold_norms"]:
            key = norm["article"], norm.get("part"), norm.get("point")
            unit = units.get(key)
            resolutions.append({
                "gold_norm": norm,
                "norm_id": unit["norm_id"] if unit and not unit["is_repealed"] else None,
                "status": "found" if unit and not unit["is_repealed"] else "not_found_in_corpus",
            })
        articles_found = all(
            (article, None, None) in units and not units[(article, None, None)]["is_repealed"]
            for article in row["target"]["gold_articles"]
        )
        fragment = row["input"]["notice_fragment"]
        quote_long_enough = bool(fragment and len(fragment["quote"].strip()) >= 20)
        row["corpus_audit"] = {
            "notice_date": notice_date,
            "notice_common_sha256": hashlib.sha256(common_text.encode("utf-8")).hexdigest(),
            "edition_id": edition_id,
            "edition_content_sha256": edition["content_sha256"],
            "date_status": date_status,
            "gold_articles_found": articles_found,
            "gold_norm_resolution": resolutions,
            "claim_quote_min_length_met": quote_long_enough,
        }
        # A runnable request is not a verdict that the legal edition is applicable.
        if date_status != "before_corpus_effective_from" and quote_long_enough:
            input_fragments = [fragment, *row["input"]["notice_context_fragments"]]
            row["pipeline_request"] = {
                "complaint_argument": row["input"]["complaint_argument"],
                "edition_id": edition_id,
                "fragments": [
                    {key: item[key] for key in ("fragment_id", "path", "role", "char_start", "char_end")}
                    for item in input_fragments
                ],
            }
        else:
            row["pipeline_request"] = None


def build_manifest(dataset: list[dict], source_hash: str) -> dict:
    groups = {row["case_group_id"]: row["split"] for row in dataset}
    if any(row["split"] != groups[row["case_group_id"]] for row in dataset):
        raise ValueError("case group crosses splits")
    return {
        "schema_version": 1,
        "split_version": SPLIT_VERSION,
        "split_rule": "sha256(split_version + NUL + case_group_id), first 64 bits < 80%: dev; else holdout",
        "source_sha256": source_hash,
        "cases": len(dataset),
        "groups": len(groups),
        "split_cases": dict(sorted(Counter(row["split"] for row in dataset).items())),
        "split_groups": dict(sorted(Counter(groups.values()).items())),
        "fragment_status": dict(sorted(Counter(row["fragment_status"] for row in dataset).items())),
        "pipeline_requests": sum(row.get("pipeline_request") is not None for row in dataset),
        "pipeline_requests_by_split": dict(sorted(Counter(
            row["split"] for row in dataset if row.get("pipeline_request") is not None
        ).items())),
        "date_status": dict(sorted(Counter(row["corpus_audit"]["date_status"] for row in dataset).items())),
        "unresolved_exact_norm_cases": sum(any(
            norm["status"] != "found" for norm in row["corpus_audit"]["gold_norm_resolution"]
        ) for row in dataset),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ANALYSIS / "simple_article_review.jsonl")
    parser.add_argument("--output", type=Path, default=ANALYSIS / "simple_article_positive.jsonl")
    parser.add_argument("--manifest", type=Path, default=ANALYSIS / "simple_article_positive_manifest.json")
    parser.add_argument("--requests-dir", type=Path, default=ANALYSIS)
    parser.add_argument("--documents-root", type=Path, default=ROOT / "data/raw/notices")
    parser.add_argument("--edition-dir", type=Path, default=ROOT / "data/law/2026-08-04")
    parser.add_argument("--expected-cases", type=int, default=216)
    parser.add_argument("--expected-groups", type=int, default=202)
    args = parser.parse_args()
    source_bytes = args.source.read_bytes()
    rows = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines() if line]
    dataset = build_dataset(rows, args.documents_root)
    add_corpus_audit(dataset, args.documents_root, args.edition_dir)
    manifest = build_manifest(dataset, hashlib.sha256(source_bytes).hexdigest())
    if (manifest["cases"], manifest["groups"]) != (args.expected_cases, args.expected_groups):
        raise ValueError(f"unexpected dataset size: {manifest['cases']} cases, {manifest['groups']} groups")
    if manifest["unresolved_exact_norm_cases"]:
        raise ValueError(f"unresolved gold norms: {manifest['unresolved_exact_norm_cases']} cases")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.requests_dir.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dataset), encoding="utf-8")
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split in ("dev", "holdout"):
        requests = (
            {"case_id": row["case_id"], "request": row["pipeline_request"]}
            for row in dataset if row["split"] == split and row["pipeline_request"] is not None
        )
        (args.requests_dir / f"simple_article_requests_{split}.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in requests),
            encoding="utf-8",
        )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
