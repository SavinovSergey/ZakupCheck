#!/usr/bin/env python3
"""Build an article-level review ledger for the narrow notice-violation task.

The old condition-locator status is deliberately not treated as a legal label:
an absent requirement, a conflict of clauses, or a mistaken participant pointer
may still be a valid article-level example. Unreviewed rows stay unreviewed.
Detailed records are written only to gitignored data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
if __package__:
    from scripts.build_argument_norm_review_queue import linked_decision, source_entries
else:
    from build_argument_norm_review_queue import linked_decision, source_entries


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def article_ids(norms: list[dict]) -> list[str]:
    return sorted({str(norm["article"]) for norm in norms
                   if norm.get("law") == "44-ФЗ" and norm.get("article")},
                  key=lambda value: (int(value.split(".")[0]), value))


DIRECT_NORM = re.compile(
    r"(?:(?:пункт[а-я]*|п\.)\s*(\d+)\s*)?"
    r"(?:(?:част[ьи]|ч\.)\s*(\d+)\s*)?"
    r"(?:стать[ьи]|ст\.)\s*(\d+)", re.IGNORECASE
)
SUBPOINT_LOCATOR = re.compile(r"^(\d+(?:\.\d+)?)\([а-яёa-z]\)$", re.IGNORECASE)


def corpus_gold_norms(norms: list[dict]) -> list[dict]:
    """Project a cited subpoint onto its addressable parent point."""
    projected = []
    for norm in norms:
        point = norm.get("point")
        match = SUBPOINT_LOCATOR.fullmatch(point) if isinstance(point, str) else None
        projected.append({**norm, "point": match.group(1)} if match else norm)
    return projected


def direct_norms_from_fas_quote(quote: str, articles: list[str]) -> list[dict]:
    """Extract only explicit, singular legal locators from a checked FAS quote."""
    found = {}
    for match in DIRECT_NORM.finditer(quote):
        point, part, article = match.groups()
        if article not in articles or (point and not part):
            continue
        key = (article, part, point)
        found[key] = {"law": "44-ФЗ", "article": article, "part": part, "point": point}
    return list(found.values())


def build_rows(first: list[dict], prefilter: list[dict], second: list[dict],
               adjudication: list[dict], overrides: list[dict]) -> list[dict]:
    second_by_number = {row["complaint_number"]: row for row in second}
    adjudicated_by_number = {row["complaint_number"]: row for row in adjudication}
    override_by_number = {row["complaint_number"]: row for row in overrides}
    if len(override_by_number) != len(overrides):
        raise ValueError("duplicate simple-scenario override")
    unknown = set(override_by_number) - set(adjudicated_by_number) - {
        row["complaint_number"] for row in first
    }
    if unknown:
        raise ValueError(f"override without adjudication: {sorted(unknown)}")

    result = []
    seen = set()
    for source_batch, items in (("batch1", first), ("batch2", prefilter)):
        for source in items:
            number = source["complaint_number"]
            if number in seen:
                raise ValueError(f"duplicate complaint: {number}")
            seen.add(number)
            row = {
                "complaint_number": number,
                "procurement_id": source["procurement_id"],
                "case_group_id": source.get("case_group_id", source["procurement_id"]),
                "source_batch": source_batch,
                "source_status": source["status"],
                "article_status": None,
                "gold_articles": [],
                "gold_norms": [],
                "article_review_note": None,
                "participant_pointer_required": False,
                "exact_notice_span_required": False,
            }
            if source_batch == "batch1":
                row["complaint_argument"] = source.get("complaint_argument")
                row["complaint_source"] = (source.get("argument_provenance") or {}).get("path")
                row["argument_provenance"] = source.get("argument_provenance")
                row["notice_fragment"] = source.get("fragment")
                decision_path, decision = linked_decision(number, source["procurement_id"])
                row["linked_decision_path"] = str(decision_path) if decision_path else None
                if source["status"] == "exclude":
                    row["article_status"] = "outside_or_unusable"
                    row["article_review_note"] = source.get("reason")
                elif decision_path is None:
                    row["article_status"] = "missing_linked_decision"
                    row["article_review_note"] = source.get("reason")
                else:
                    # A verified condition/argument alone is not a checked FAS norm.
                    row["article_status"] = "needs_claim_specific_fas_review"
                    row["article_review_note"] = source.get("reason")
                override = override_by_number.get(number)
                if override:
                    if source["status"] not in {"ready", "hold"} or decision is None:
                        raise ValueError(f"first-batch override lacks argument or decision: {number}")
                    if source["status"] == "ready":
                        provenance = source["argument_provenance"]
                        complaint_text = Path(provenance["path"]).read_text(encoding="utf-8")
                        if (hashlib.sha256(complaint_text.encode()).hexdigest() != provenance["source_sha256"]
                                or complaint_text[provenance["anchor_char_start"]:
                                                  provenance["anchor_char_end"]] != provenance["anchor_quote"]):
                            raise ValueError(f"first-batch complaint source changed: {number}")
                    else:
                        complaint_root = ROOT / "data/raw/fas" / number
                        entries = source_entries(complaint_root, complaint=True)
                        if len(entries) != 1 or not override.get("argument_needle") \
                                or not override.get("complaint_argument"):
                            raise ValueError(f"first-batch hold lacks primary complaint: {number}")
                        complaint_path = complaint_root / entries[0][1]
                        complaint_text = complaint_path.read_text(encoding="utf-8")
                        offset = complaint_text.find(override["argument_needle"])
                        if offset < 0:
                            raise ValueError(f"first-batch argument evidence absent: {number}")
                        row["complaint_argument"] = override["complaint_argument"]
                        row["complaint_source"] = str(complaint_path)
                        row["argument_provenance"] = {
                            "path": str(complaint_path),
                            "source_sha256": hashlib.sha256(complaint_text.encode()).hexdigest(),
                            "anchor_char_start": offset,
                            "anchor_char_end": offset + len(override["argument_needle"]),
                            "anchor_quote": override["argument_needle"],
                        }
                    quote = override.get("fas_article_quote") or override.get("decision_rejection_quote")
                    if not quote or quote not in decision:
                        raise ValueError(f"first-batch FAS evidence absent: {number}")
                    if override.get("status") == "rejected":
                        row["article_status"] = "fas_rejected_selected_argument"
                        row["decision_rejection_quote"] = quote
                    else:
                        if not override.get("gold_articles"):
                            raise ValueError(f"first-batch gold articles absent: {number}")
                        row["article_status"] = "confirmed_article"
                        row["gold_articles"] = override["gold_articles"]
                        row["gold_norms"] = override.get("gold_norms", direct_norms_from_fas_quote(
                            quote, override["gold_articles"]))
                        if override.get("complaint_argument"):
                            row["complaint_argument"] = override["complaint_argument"]
                        if not row["complaint_argument"]:
                            raise ValueError(f"confirmed row lacks selected argument: {number}")
                        row["fas_article_quote"] = quote
                    row["article_review_note"] = override["note"]
            else:
                condition = second_by_number.get(number)
                legal = adjudicated_by_number.get(number)
                if source["status"] == "exclude":
                    row["article_status"] = "prefilter_excluded"
                    row["article_review_note"] = source.get("reason")
                elif condition is None or legal is None:
                    row["article_status"] = "missing_source_or_screening"
                    row["article_review_note"] = source.get("reason")
                else:
                    row["condition_status"] = condition["status"]
                    row["complaint_argument"] = legal["complaint_argument"]
                    row["complaint_source"] = legal["complaint_source"]
                    row["linked_decision_path"] = legal["linked_decision_path"]
                    row["notice_fragment"] = legal["notice_fragment"]
                    row["notice_additional_fragments"] = legal.get("notice_additional_fragments", [])
                    row["fas_review_evidence"] = legal.get("fas_review_evidence")
                    if legal["status"] == "confirmed":
                        row["article_status"] = "confirmed_article"
                        row["gold_articles"] = article_ids(legal["norms"])
                        source_norms = [n for n in legal["norms"] if n.get("law") == "44-ФЗ"]
                        row["gold_norms"] = corpus_gold_norms(source_norms)
                        if row["gold_norms"] != source_norms:
                            row["fas_exact_norms"] = source_norms
                        row["fas_support"] = legal["fas_support"]
                        row["fas_norm_finding"] = legal["fas_norm_finding"]
                        row["article_review_note"] = "Existing claim-specific FAS label; exact locator not required for this task."
                    elif legal["status"] == "exclude_fas_rejected_selected_argument":
                        row["article_status"] = "fas_rejected_selected_argument"
                    elif legal["status"] == "hold_no_linked_fas_decision":
                        row["article_status"] = "missing_linked_decision"
                    else:
                        row["article_status"] = "needs_claim_specific_fas_review"
                        row["article_review_note"] = legal.get("review_note", legal["status"])
                    override = override_by_number.get(number)
                    if override:
                        if legal["status"] != "hold_reviewed" or not legal["linked_decision_path"]:
                            raise ValueError(f"override not based on reviewed hold: {number}")
                        decision = Path(legal["linked_decision_path"]).read_text(encoding="utf-8")
                        quote = override["fas_article_quote"]
                        if quote not in decision:
                            raise ValueError(f"FAS article evidence absent: {number}")
                        if not override["gold_articles"]:
                            raise ValueError(f"override without article: {number}")
                        row["article_status"] = "confirmed_article"
                        row["gold_articles"] = override["gold_articles"]
                        row["gold_norms"] = override.get("gold_norms", direct_norms_from_fas_quote(
                            quote, override["gold_articles"]))
                        if override.get("complaint_argument"):
                            row["complaint_argument"] = override["complaint_argument"]
                        if not row["complaint_argument"]:
                            raise ValueError(f"confirmed row lacks selected argument: {number}")
                        row["fas_article_quote"] = quote
                        row["article_review_note"] = override["note"]
            if row["article_status"] == "confirmed_article" and not row["gold_articles"]:
                raise ValueError(f"confirmed row lacks 44-FZ article: {number}")
            if row["article_status"] == "confirmed_article" and not row.get("complaint_argument"):
                raise ValueError(f"confirmed row lacks complaint argument: {number}")
            if not {norm["article"] for norm in row["gold_norms"]}.issubset(row["gold_articles"]):
                raise ValueError(f"norm article outside gold article set: {number}")
            result.append(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overrides", type=Path,
                        default=ANALYSIS / "simple_article_manual_overrides.jsonl")
    parser.add_argument("--argument-summaries", type=Path,
                        default=ANALYSIS / "simple_article_argument_summaries.json")
    parser.add_argument("--output", type=Path,
                        default=ANALYSIS / "simple_article_review.jsonl")
    args = parser.parse_args()
    overrides = read_jsonl(args.overrides) if args.overrides.exists() else []
    if args.argument_summaries.exists():
        summaries = json.loads(args.argument_summaries.read_text(encoding="utf-8"))
        override_by_number = {row["complaint_number"]: row for row in overrides}
        if not set(summaries).issubset(override_by_number):
            raise ValueError("argument summary without manual override")
        for number, argument in summaries.items():
            override_by_number[number]["complaint_argument"] = argument
    rows = build_rows(
        read_jsonl(ANALYSIS / "argument_condition_pairs_new.jsonl"),
        read_jsonl(ANALYSIS / "complaint_condition_prefilter_batch2.jsonl"),
        read_jsonl(ANALYSIS / "argument_condition_pairs_batch2.jsonl"),
        read_jsonl(ANALYSIS / "argument_norm_adjudication_batch2.jsonl"),
        overrides,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8")
    print(f"rows={len(rows)} statuses={dict(Counter(row['article_status'] for row in rows))}")


if __name__ == "__main__":
    main()
