#!/usr/bin/env python3
"""Rank notice passages for manual locator review; never assign ready labels.

This is a screening tool for the local, gitignored pair pool. Its output is
not a verified annotation: a reviewer must inspect the complaint and original
notice file before choosing an exact passage.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

if __package__:
    from scripts.prepare_condition_pair_review import ROOT, source_entries
else:
    from prepare_condition_pair_review import ROOT, source_entries


TOKEN = re.compile(r"[а-яёa-z0-9]{3,}", re.I)
STOP = set("""закупки закупке закупку заказчик заказчика участник участника
федерального закона контрактной системе соответствии требования установлено
указано извещения извещении документов документом товаров работ услуг
российской федерации настоящего является случае должны предусмотрено проведение
информации установленной применения согласно пункт части статьей статью статья
постановления правительства российской заказчиком заявитель также который
данной однако которых которое может учетом состав при для что или как это
также быть данного данного указанных отношении наличие условия требования
выполнения участию настоящий документации согласно представления""".split())


def terms(text: str) -> list[str]:
    return [word for word in TOKEN.findall(text.casefold()) if word not in STOP]


def passages(text: str) -> list[tuple[int, int]]:
    """Return source spans, keeping each paragraph or bounded window intact."""
    spans = []
    for match in re.finditer(r"[^\n]+", text):
        start, end = match.span()
        if end - start < 35:
            continue
        if end - start <= 900:
            spans.append((start, end))
        else:
            for pos in range(start, end, 650):
                spans.append((pos, min(pos + 850, end)))
    return spans


def rank_pair(row: dict, limit: int = 8) -> list[dict]:
    complaint = Path(row["complaint_path"]).read_text(encoding="utf-8")
    # The first page is usually names, addresses and procedural boilerplate.
    query = Counter(terms(complaint[min(len(complaint), 700):min(len(complaint), 12000)]))
    notice_root = ROOT / "data/raw/notices" / row["procurement_id"]
    source_passages = []
    for source, relative in source_entries(notice_root, complaint=False):
        path = notice_root / relative
        content = path.read_text(encoding="utf-8")
        for start, end in passages(content):
            tokens = Counter(terms(content[start:end]))
            if tokens:
                source_passages.append((str(path), source, start, end, content[start:end], tokens))
    if not source_passages:
        return []
    df = Counter()
    for _, _, _, _, _, token_count in source_passages:
        df.update(token_count.keys())
    count = len(source_passages)
    scored = []
    for path, source, start, end, quote, token_count in source_passages:
        score = sum(min(query[word], 3) * min(freq, 2) *
                    math.log(1 + (count + 0.5) / (df[word] + 0.5))
                    for word, freq in token_count.items() if word in query)
        if score:
            scored.append((score, path, start, {
                "source": source, "path": path, "char_start": start,
                "char_end": end, "quote": quote, "score": round(score, 3),
            }))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    output = []
    for _, _, _, candidate in scored:
        if any(candidate["path"] == old["path"] and
               abs(candidate["char_start"] - old["char_start"]) < 500
               for old in output):
            continue
        output.append(candidate)
        if len(output) >= limit:
            break
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path,
                        default=ROOT / "data/analysis/condition_pair_subset_new.jsonl")
    parser.add_argument("--candidate-pairs", type=Path,
                        help="Screen unreviewed pairs without a lexical match")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/argument_condition_locator_screen.jsonl")
    args = parser.parse_args()
    if args.candidate_pairs is not None:
        rows = [json.loads(line) for line in args.candidate_pairs.read_text(encoding="utf-8").splitlines()]
        screened = []
        for row in rows:
            if row["candidates"] or row.get("reason") == "missing_notice_download":
                continue
            complaint_root = ROOT / "data/raw/fas" / row["complaint_number"]
            sources = source_entries(complaint_root, complaint=True)
            ranked = []
            for _, relative in sources:
                complaint_path = complaint_root / relative
                ranked.extend(rank_pair({
                    "complaint_path": str(complaint_path),
                    "procurement_id": row["procurement_id"],
                }))
            ranked.sort(key=lambda item: (-item["score"], item["path"], item["char_start"]))
            screened.append({
                "complaint_number": row["complaint_number"],
                "procurement_id": row["procurement_id"],
                "complaint_paths": [str(complaint_root / relative) for _, relative in sources],
                "candidates": ranked[:8],
            })
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                       for row in screened), encoding="utf-8")
        print(f"screened={len(screened)} with_candidates={sum(bool(row['candidates']) for row in screened)} output={args.output}")
        return
    rows = [json.loads(line) for line in args.pairs.read_text(encoding="utf-8").splitlines()]
    screened = []
    for row in rows:
        if row["status"] != "include_pair_only":
            continue
        screened.append({"complaint_number": row["complaint_number"],
                         "procurement_id": row["procurement_id"],
                         "complaint_path": row["complaint_path"],
                         "candidates": rank_pair(row)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                   for row in screened), encoding="utf-8")
    print(f"screened={len(screened)} output={args.output}")


if __name__ == "__main__":
    main()
