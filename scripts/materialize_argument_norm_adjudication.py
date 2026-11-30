#!/usr/bin/env python3
"""Materialize a conservative, source-checked adjudication ledger.

Manual labels are kept in gitignored data/analysis. An overall upheld FAS
complaint or an article mentioned in a decision never becomes a positive label
without an explicit case-specific reviewer entry linking the selected claim,
notice condition, FAS finding, and legal provision.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

if __package__:
    from scripts.prepare_condition_pair_review import ROOT
else:
    from prepare_condition_pair_review import ROOT


def exact_span(source: str, needle: str, *, after: int = 0,
               max_distance: int | None = None) -> dict:
    offset = source.find(needle, after)
    if offset < 0 or (max_distance is not None and offset - after > max_distance):
        raise ValueError(f"review evidence missing or too far: {needle!r}")
    return {"char_start": offset, "char_end": offset + len(needle), "quote": needle}


def expand_labels(labels: list[dict], rows: list[dict]) -> dict[str, dict]:
    expanded: dict[str, dict] = {}
    for label in labels:
        if "complaint_numbers" in label:
            wanted = set(label["complaint_numbers"])
            matches = [row for row in rows if row["complaint_number"] in wanted]
            if len(wanted) != len(label["complaint_numbers"]):
                raise ValueError(f"duplicate complaint numbers in label: {label}")
        elif "complaint_number" in label:
            matches = [row for row in rows if row["complaint_number"] == label["complaint_number"]]
        else:
            matches = [row for row in rows if row["case_group_id"] == label["case_group_id"]]
        if len(matches) != label["expected_count"]:
            raise ValueError(f"review group count changed: {label}")
        for row in matches:
            number = row["complaint_number"]
            if number in expanded:
                raise ValueError(f"duplicate manual adjudication: {number}")
            expanded[number] = label
    return expanded


def adjudicate(rows: list[dict], labels: list[dict]) -> list[dict]:
    selected = expand_labels(labels, rows)
    result = []
    for row in rows:
        number = row["complaint_number"]
        label = selected.get(number)
        record = {
            "complaint_number": number,
            "procurement_id": row["procurement_id"],
            "case_group_id": row["case_group_id"],
            "complaint_argument": row["complaint_argument"],
            "complaint_argument_candidate": row["complaint_argument_candidate"],
            "complaint_source": row["complaint_source"],
            "complaint_source_sha256": row["complaint_source_sha256"],
            "notice_fragment": row["notice_candidate"],
            "linked_decision_path": row["linked_decision_path"],
            "linked_decision_sha256": row["linked_decision_sha256"],
            "law_edition_applicability": row["law_edition_applicability"],
            "norms": [],
            "fas_support": None,
            "fas_norm_finding": None,
        }
        if label is None:
            if not row["decision_present"]:
                record["status"] = "hold_no_linked_fas_decision"
            elif row["complaint_argument"] is None:
                record["status"] = "needs_argument_and_notice_review"
            else:
                record["status"] = "needs_claim_specific_fas_review"
            result.append(record)
            continue
        path = row["linked_decision_path"]
        if path is None:
            raise ValueError(f"manual label lacks linked decision: {number}")
        complaint_text = Path(row["complaint_source"]).read_text(encoding="utf-8")
        if hashlib.sha256(complaint_text.encode()).hexdigest() != row["complaint_source_sha256"]:
            raise ValueError(f"complaint source changed: {number}")
        if label["status"] == "hold":
            reason = label.get("review_reason_code")
            if reason not in {"notice_version_conflict", "missing_notice_evidence",
                              "claim_decision_ambiguity", "requires_multiple_fragments",
                              "outside_one_argument_scenario"}:
                raise ValueError(f"unknown hold reason: {number}")
            if not label.get("review_note") or not label.get("argument_needle") \
                    or not label.get("decision_needle"):
                raise ValueError(f"hold lacks source-backed review note: {number}")
            record["complaint_argument_source_span"] = exact_span(
                complaint_text, label["argument_needle"])
            decision = Path(path).read_text(encoding="utf-8")
            if hashlib.sha256(decision.encode()).hexdigest() != row["linked_decision_sha256"]:
                raise ValueError(f"linked FAS decision changed: {number}")
            record["fas_review_evidence"] = exact_span(decision, label["decision_needle"])
            record["review_reason_code"] = reason
            record["review_note"] = label["review_note"]
            record["status"] = "hold_reviewed"
            result.append(record)
            continue
        if row["complaint_argument"] is None or "argument_needle" in label:
            if not label.get("argument_needle") or not label.get("argument_summary"):
                raise ValueError(f"manual label lacks verified argument: {number}")
            record["complaint_argument"] = label["argument_summary"]
            record["complaint_argument_source_span"] = exact_span(
                complaint_text, label["argument_needle"])
        if (row["notice_candidate"]["review_status"] == "verified_source_locator"
                and "notice_relative_path" not in label):
            notice = row["notice_candidate"]
        else:
            if not label.get("notice_relative_path") or not label.get("notice_needle"):
                raise ValueError(f"manual label lacks verified notice locator: {number}")
            notice_root = ROOT / "data/raw/notices" / row["procurement_id"] / "text"
            notice_path = (notice_root / label["notice_relative_path"]).resolve()
            if not notice_path.is_relative_to(notice_root.resolve()):
                raise ValueError(f"manual notice locator outside procurement: {number}")
            notice_text = notice_path.read_text(encoding="utf-8")
            notice = {
                "path": str(notice_path),
                **exact_span(notice_text, label["notice_needle"]),
                "source_sha256": hashlib.sha256(notice_text.encode()).hexdigest(),
                "review_status": "manually_verified_source_locator",
            }
            record["notice_fragment"] = notice
        if "notice_source_kind" in label:
            record["notice_source_kind"] = label["notice_source_kind"]
        notice_text = Path(notice["path"]).read_text(encoding="utf-8")
        if (notice_text[notice["char_start"]:notice["char_end"]] != notice["quote"]
                or hashlib.sha256(notice_text.encode()).hexdigest() != notice["source_sha256"]):
            raise ValueError(f"notice source changed: {number}")
        record["notice_additional_fragments"] = []
        notice_root = (ROOT / "data/raw/notices" / row["procurement_id"] / "text").resolve()
        for extra in label.get("notice_additional", []):
            extra_path = (notice_root / extra["relative_path"]).resolve()
            if not extra_path.is_relative_to(notice_root):
                raise ValueError(f"additional notice locator outside procurement: {number}")
            extra_text = extra_path.read_text(encoding="utf-8")
            record["notice_additional_fragments"].append({
                "path": str(extra_path), **exact_span(extra_text, extra["needle"]),
                "source_sha256": hashlib.sha256(extra_text.encode()).hexdigest(),
                "review_status": "manually_verified_source_locator",
            })
        decision = Path(path).read_text(encoding="utf-8")
        if hashlib.sha256(decision.encode()).hexdigest() != row["linked_decision_sha256"]:
            raise ValueError(f"linked FAS decision changed: {number}")
        support = exact_span(decision, label["support_needle"])
        record["fas_support"] = support
        if label["status"] == "confirmed":
            norm_finding = exact_span(decision, label["norm_needle"],
                                      after=support["char_end"], max_distance=2500)
            record["fas_norm_finding"] = norm_finding
            record["norms"] = label["norms"]
            if not record["norms"]:
                raise ValueError(f"confirmed row has no norm: {number}")
            record["status"] = "confirmed"
        elif label["status"] == "rejected":
            record["status"] = "exclude_fas_rejected_selected_argument"
        else:
            raise ValueError(f"unknown label status: {label['status']}")
        result.append(record)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path,
                        default=ROOT / "data/analysis/argument_norm_review_queue_batch2.jsonl")
    parser.add_argument("--labels", type=Path,
                        default=ROOT / "data/analysis/argument_norm_manual_labels_batch2.jsonl")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/argument_norm_adjudication_batch2.jsonl")
    args = parser.parse_args()
    read = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    rows = adjudicate(read(args.queue), read(args.labels))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8")
    print(f"adjudication={len(rows)} statuses={dict(Counter(row['status'] for row in rows))}")


if __name__ == "__main__":
    main()
