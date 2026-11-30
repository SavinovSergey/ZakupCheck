#!/usr/bin/env python3
"""Build a source-linked, *unverified* legal review queue for new pairs.

This script never promotes a complaint citation or a FAS disposition to gold.
The two are separate clues for a human review of the selected argument.
Raw case text stays in gitignored data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from scripts.prepare_condition_pair_review import ROOT, source_entries
else:
    from prepare_condition_pair_review import ROOT, source_entries


ARTICLE = re.compile(r"\bст(?:атья|атьи|атье|атью|\.)\s*(\d+(?:\.\d+)?)", re.I)
PART = re.compile(r"\bч(?:асть|асти|астью|\.)\s*(\d+(?:\.\d+)?)", re.I)
POINT = re.compile(r"\bп(?:ункт|ункта|ункте|унктом|\.)\s*(\d+(?:\.\d+)?)", re.I)
LAW_44 = re.compile(r"44\s*[-–‑]?\s*ФЗ|Закона?\s+о\s+контрактной\s+системе", re.I)
DECISION = re.compile(r"Р\s*Е\s*Ш\s*И\s*Л\s*[АИО]", re.I)
DECISION_TITLE = re.compile(r"Р\s*Е\s*Ш\s*Е\s*Н\s*И\s*Е", re.I)
CLAIM_START = re.compile(
    r"(?:Довод\s*№?\s*1\b|Суть\s+(?:нарушени[яй]|жалобы)|"
    r"В\s+ч[её]м\s+выражено\s+нарушение|Обжалуемые\s+положения|"
    r"Неприменение\s+национального\s+режима|"
    r"Содержание\s+и\s+обоснование\s+жалобы)", re.I,
)


def source_refs(text: str, valid_articles: set[str], *, max_distance: int = 95) -> list[dict]:
    """Extract explicitly cited law locations; preserve uncertainty.

    A point or part is attached only when it directly precedes the article.
    We do not infer an article from a generic discussion of a different law.
    """
    refs = []
    for match in ARTICLE.finditer(text):
        article = match.group(1)
        if article not in valid_articles:
            continue
        left = text[max(0, match.start() - max_distance):match.start()]
        right = text[match.end():match.end() + max_distance]
        if not LAW_44.search(left + text[match.start():match.end()] + right):
            continue
        prefix = left.rstrip()
        part_match = re.search(r"(?:ч(?:асть|асти|астью|\.)\s*"
                               r"(\d+(?:\.\d+)?))\s*$", prefix, re.I)
        part = part_match.group(1) if part_match else None
        if part_match:
            prefix = prefix[:part_match.start()].rstrip()
        point_match = re.search(r"(?:п(?:ункт|ункта|ункте|унктом|\.)\s*"
                                r"(\d+(?:\.\d+)?))\s*$", prefix, re.I)
        point = point_match.group(1) if point_match else None
        # A bare "пункт ... статьи" without a part is not a NormUnit point.
        refs.append({
            "article": article, "part": part, "point": point,
            "source_char_start": match.start(), "source_char_end": match.end(),
            "context": text[max(0, match.start() - 65):match.end() + 70],
        })
    return refs


def claim_excerpt(text: str) -> dict:
    """Give a reviewer a source span, not a generated legal conclusion."""
    start_search = min(450, len(text))
    match = CLAIM_START.search(text, start_search)
    start = match.start() if match else start_search
    end = min(len(text), start + 900)
    return {"char_start": start, "char_end": end, "quote": text[start:end],
            "review_status": "source_excerpt_not_semantically_verified"}


def linked_decision(complaint_number: str, procurement_id: str) -> tuple[Path | None, str | None]:
    """Select only a decision explicitly tied to this procurement.

    A complainant may attach decisions from unrelated cases as precedents. A
    filename containing ``решение`` is not evidence that the file adjudicates
    this complaint. Ambiguous or unlinked files remain for manual review.
    """
    root = ROOT / "data/raw/fas" / complaint_number / "text"
    matches: dict[str, tuple[Path, str]] = {}
    for path in root.rglob("*.txt"):
        name = path.name.casefold()
        if (path.name.startswith("_") or name == "card_information.txt"
                or "приложени" in name or name.startswith("жалоб")
                or ("предписан" in name and "решен" not in name)):
            continue
        content = path.read_text(encoding="utf-8")
        if (procurement_id not in content or not DECISION_TITLE.search(content[:3500])
                or not DECISION.search(content)):
            continue
        matches.setdefault(hashlib.sha256(content.encode()).hexdigest(), (path, content))
    if len(matches) == 1:
        return next(iter(matches.values()))
    return None, None


def review_rows(rows: list[dict], candidates: dict[str, dict],
                screens: dict[str, dict], norms: list[dict]) -> list[dict]:
    valid_articles = {norm["article"] for norm in norms if not norm["is_repealed"]}
    by_location = {(norm["article"], norm["part"], norm["point"]): norm
                   for norm in norms if not norm["is_repealed"]}
    output = []
    for row in rows:
        if row["status"] not in {"ready", "awaiting_document_locator"}:
            continue
        number = row["complaint_number"]
        if row["status"] == "ready":
            complaint_path = Path(row["argument_provenance"]["path"])
            argument = row["complaint_argument"]
            document = dict(row["fragment"], review_status="verified_source_locator")
        else:
            complaint_root = ROOT / "data/raw/fas" / number
            sources = source_entries(complaint_root, complaint=True)
            if not sources:
                raise ValueError(f"no primary complaint source: {number}")
            complaint_path = complaint_root / sources[0][1]
            argument = None
            lexical = screens.get(number, {}).get("candidates", [])
            if lexical:
                item = lexical[0]
                document = {key: item[key] for key in
                            ("path", "char_start", "char_end", "quote")}
            else:
                item = candidates[number]["candidates"][0]
                document = {
                    "path": item["document_path"],
                    "char_start": item["document_char_start"],
                    "char_end": item["document_char_end"],
                    "quote": item["document_quote"],
                }
            document["review_status"] = "search_candidate_not_verified"
        complaint_text = complaint_path.read_text(encoding="utf-8")
        refs = source_refs(complaint_text, valid_articles)
        for ref in refs:
            norm = by_location.get((ref["article"], ref["part"], ref["point"]))
            if norm is None and ref["part"]:
                norm = by_location.get((ref["article"], ref["part"], None))
            if norm is None:
                norm = by_location.get((ref["article"], None, None))
            ref["comparison_norm_id_2026_08_04"] = norm["norm_id"] if norm else None
        notice_text = Path(document["path"]).read_text(encoding="utf-8")
        if notice_text[document["char_start"]:document["char_end"]] != document["quote"]:
            raise ValueError(f"notice candidate lost source span: {number}")
        notice_path = Path(document["path"])
        notice_root = ROOT / "data/raw/notices" / row["procurement_id"]
        if not notice_path.resolve().is_relative_to(notice_root.resolve()):
            raise ValueError(f"notice candidate outside procurement: {number}")
        document["source_sha256"] = hashlib.sha256(notice_text.encode()).hexdigest()
        decision_path, decision_text = linked_decision(number, row["procurement_id"])
        disposition_refs = []
        if decision_text is not None:
            headings = list(DECISION.finditer(decision_text))
            if headings:
                conclusion = decision_text[headings[-1].start():headings[-1].start() + 2200]
                disposition_refs = source_refs(conclusion, valid_articles)
        output.append({
            "complaint_number": number,
            "procurement_id": row["procurement_id"],
            "case_group_id": row["case_group_id"],
            "status": "needs_joint_legal_review",
            "law_edition_applicability": "unverified_for_notice_date",
            "complaint_argument": argument,
            "complaint_argument_candidate": claim_excerpt(complaint_text),
            "complaint_source": str(complaint_path),
            "complaint_source_sha256": hashlib.sha256(complaint_text.encode()).hexdigest(),
            "notice_candidate": document,
            "complaint_44fz_refs": refs,
            "fas_disposition_44fz_refs": disposition_refs,
            "linked_decision_path": str(decision_path) if decision_path else None,
            "linked_decision_sha256": (hashlib.sha256(decision_text.encode()).hexdigest()
                                        if decision_text is not None else None),
            "decision_present": decision_text is not None,
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path,
                        default=ROOT / "data/analysis/argument_condition_pairs_batch2.jsonl")
    parser.add_argument("--candidates", type=Path,
                        default=ROOT / "data/analysis/condition_pair_review_candidates_batch2.jsonl")
    parser.add_argument("--screens", type=Path,
                        default=ROOT / "data/analysis/argument_condition_locator_screen_batch2.jsonl")
    parser.add_argument("--norms", type=Path,
                        default=ROOT / "data/law/2026-08-04/norm_units.jsonl")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/argument_norm_review_queue_batch2.jsonl")
    args = parser.parse_args()
    read_jsonl = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
    rows = review_rows(
        read_jsonl(args.pairs),
        {item["complaint_number"]: item for item in read_jsonl(args.candidates)},
        {item["complaint_number"]: item for item in read_jsonl(args.screens)},
        read_jsonl(args.norms),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8")
    counts = Counter((bool(row["complaint_44fz_refs"]), bool(row["fas_disposition_44fz_refs"]))
                     for row in rows)
    print(f"review_queue={len(rows)} references={dict(counts)} output={args.output}")


if __name__ == "__main__":
    main()
