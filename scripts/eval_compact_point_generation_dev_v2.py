#!/usr/bin/env python3
"""Paired diagnostic generation for compact exact-point evidence on dev v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from generate.llama_server import LlamaServerGenerator
from index.grounded_retrieval import RetrievalEvidence
from pipeline import GroundedArgumentPipeline
from schemas.corpus import Chunk
from schemas.grounded import ArgumentRequest
from validate.grounding import load_fragments
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_compact_point_evidence_dev_v2 as compact
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy
from scripts import eval_parent_child_late_evidence_dev_v2 as late
from scripts import eval_evidence_order_generation_dev_v2 as order
from scripts import run_late_evidence_generation_dev_v2 as prior

TRACE = ROOT / "data/analysis/compact_point_generation_dev_v2.jsonl"
REPORT = ROOT / "evals/reports/compact_point_generation_dev_v2.md"
METHOD = "compact_all"


def gained_cases(state: dict) -> list[str]:
    old = {(row["case_id"], row["gold_norm_id"]): row for row in state["rows"]
           if row["method"] == "combined"}
    gained = {row["case_id"] for row in state["rows"]
              if row["method"] == METHOD and row["budget_hit"]
              and not old[row["case_id"], row["gold_norm_id"]]["budget_hit"]}
    if len(gained) != 6:
        raise ValueError(f"frozen compact gain cohort changed: {len(gained)}")
    return sorted(gained)


def paired_packs() -> list[tuple[dict, dict]]:
    state = json.loads(compact.TRACE.read_text(encoding="utf-8"))
    if (state["meta"]["evidence_trace_sha256"] != base.sha256(
            ROOT / "data/analysis/parent_child_evidence_dev_gold_v2.json")):
        raise ValueError("compact trace was built from different evidence")
    wanted = set(gained_cases(state))
    source = {row["case_id"]: row for row in prior.read_jsonl(prior.PACKS["reserve_full_part"])}
    compact_packs = {row["case_id"]: row for row in state["packs"] if row["method"] == METHOD}
    _, _, _, chunks, units, _ = v2.load_audited(hierarchy.input_args())
    by_chunk_id = {chunk.chunk_id: chunk for chunk in chunks}
    pairs = []
    for case_id in sorted(wanted):
        old = source[case_id]
        record = compact_packs[case_id]
        pack = json.loads(prior.canonical(old))
        pack["method"] = METHOD
        evidence = []
        for chunk_id in record["budget_chunk_ids"]:
            if chunk_id.startswith("exact_point:"):
                unit = units[chunk_id.removeprefix("exact_point:")]
                chunk = Chunk(chunk_id=chunk_id, edition_id=unit.edition_id,
                              chunking="point", text=unit.text,
                              char_start=unit.char_start, char_end=unit.char_end,
                              norm_ids=[unit.norm_id])
            else:
                chunk = late.source_chunk(chunk_id, by_chunk_id, units)
            evidence.append(chunk.model_dump(mode="json"))
        pack["retrieval"]["scored_chunk_ids"] = record["selected_chunk_ids"]
        pack["retrieval"]["evidence"] = evidence
        pack["diagnostic_budget"]["estimated_tokens"] = record["packed_cost"]
        if (len(evidence) > 20 or record["packed_cost"] > 3000
                or pack["request"] != old["request"]
                or pack["fragments"] != old["fragments"]
                or pack["retrieval"]["article_ids"] != old["retrieval"]["article_ids"]):
            raise ValueError(f"invalid compact pack: {case_id}")
        pairs.append((old, pack))
    if len(pairs) != 6:
        raise ValueError("incomplete compact generation cohort")
    return pairs


def run(args: argparse.Namespace) -> None:
    pairs = paired_packs()
    settings = prior.model_settings(args)
    old_traces = prior.existing_traces(settings)
    existing = {row["case_id"]: row for row in prior.read_jsonl(TRACE)} if TRACE.exists() else {}
    if any((old["case_id"], "reserve_full_part") not in old_traces for old, _ in pairs):
        raise ValueError("missing frozen reserve responses")
    generator = LlamaServerGenerator(
        base_url=args.base_url, model=args.model, temperature=args.temperature,
        max_tokens=args.max_tokens, timeout_seconds=args.timeout_seconds,
        seed=args.seed, enable_thinking=args.thinking)
    retriever = order.StaticRetriever()
    pipeline = GroundedArgumentPipeline(
        edition_dir=args.edition_dir, documents_root=args.documents_root,
        retriever=retriever, generator=generator)
    for old, pack in pairs:
        case_id = pack["case_id"]
        digest = prior.sha(pack)
        if case_id in existing:
            if existing[case_id]["pack_sha256"] != digest or existing[case_id]["model_settings"] != settings:
                raise ValueError(f"saved compact response settings changed: {case_id}")
            print(f"reused {case_id}", flush=True)
            continue
        request = ArgumentRequest.model_validate(pack["request"])
        loaded = load_fragments(request, args.documents_root)
        frozen = {fragment["fragment_id"]: fragment for fragment in pack["fragments"]}
        if len(loaded) != len(frozen) or any(
            item.spec.fragment_id not in frozen
            or prior.file_sha(item.source_path) != frozen[item.spec.fragment_id]["source_sha256"]
            for item in loaded
        ):
            raise ValueError(f"notice source changed: {case_id}")
        data = pack["retrieval"]
        retriever.evidence = RetrievalEvidence(
            article_ids=data["article_ids"],
            chunks=[Chunk.model_validate(item) for item in data["evidence"]],
            scored_chunk_ids=data["scored_chunk_ids"])
        result, trace = pipeline.run(request)
        trace.update({"case_id": case_id, "method": METHOD,
                      "pack_sha256": digest, "model_settings": settings})
        TRACE.parent.mkdir(parents=True, exist_ok=True)
        with TRACE.open("a", encoding="utf-8") as handle:
            handle.write(prior.canonical(trace) + "\n")
        print(f"{case_id}: {result.status} / {result.reason_code or 'remark'}", flush=True)


def summarize(args: argparse.Namespace) -> None:
    pairs = paired_packs()
    settings = prior.model_settings(args)
    old_traces = prior.existing_traces(settings)
    new_traces = {row["case_id"]: row for row in prior.read_jsonl(TRACE)}
    if len(new_traces) != len(pairs):
        raise ValueError("incomplete compact response trace")
    labels = {row["case_id"]: row for row in prior.read_jsonl(prior.CASES)}
    rows = []
    for old, pack in pairs:
        case_id = old["case_id"]
        first = old_traces[case_id, "reserve_full_part"]
        second = new_traces[case_id]
        if (first["pack_sha256"] != prior.sha(old)
                or second["pack_sha256"] != prior.sha(pack)
                or second["model_settings"] != settings):
            raise ValueError(f"saved response differs from pack: {case_id}")
        gold = {prior.gold_id(spec) for spec in labels[case_id]["target"]["gold_norms"]}
        def result_info(trace: dict) -> dict:
            result = trace["result"]
            remark = result.get("remark") or {}
            norm = remark.get("norm_id")
            return {"status": result["status"], "reason": result.get("reason_code"),
                    "norm": norm, "gold": prior.matches_gold(norm, gold)}
        rows.append((case_id, gold, result_info(first), result_info(second),
                     [item["chunk_id"] for item in pack["retrieval"]["evidence"]
                      if item["chunk_id"].startswith("exact_point:")]))
    a = [row[2] for row in rows]
    b = [row[3] for row in rows]
    lines = ["# Генерация с компактными точными пунктами · dev v2", "",
             "Сравнены шесть кейсов, где `compact_all` добавил gold-норму в диагностический "
             "контекст по сравнению с `combined`. Контроль — прежний `reserve_full_part`, "
             "который также содержит эти gold-нормы. Запрос, исходные фрагменты, рейтинг "
             "статей и модель одинаковы. В новом плече полная часть заменена набором "
             "коротких точных пунктов, поэтому меняются длина и порядок evidence. "
             "Gold служит выбору диагностической когорты и оценке, не сборке пакета.", "",
             f"Модель `{args.model}`, temperature={args.temperature}, seed={args.seed}, "
             f"max_tokens={args.max_tokens}, thinking={args.thinking}.", "",
             "| На 6 кейсах | Полная часть | Короткие пункты |",
             "|---|---:|---:|",
             f"| Замечание с проверенными цитатами | {sum(x['status']=='remark' for x in a)} | {sum(x['status']=='remark' for x in b)} |",
             f"| Выбрана gold-норма | {sum(x['gold'] for x in a)} | {sum(x['gold'] for x in b)} |",
             f"| Воздержание | {sum(x['status']=='insufficient_evidence' for x in a)} | {sum(x['status']=='insufficient_evidence' for x in b)} |",
             "", "| Кейс | Gold | Полная часть | Короткие пункты | Число коротких пунктов |",
             "|---|---|---|---|---:|"]
    for case_id, gold, first, second, exact_ids in rows:
        def display(item: dict) -> str:
            return f"{item['status']} / `{item['norm'] or item['reason'] or '—'}`"
        lines.append(f"| `{case_id}` | {', '.join('`'+norm+'`' for norm in sorted(gold))} "
                     f"| {display(first)} | {display(second)} | {len(exact_ids)} |")
    lines.extend(["", "Повторяющиеся кейсы п. 4 ч. 2 ст. 42 относятся к одной группе, "
                  "поэтому шесть строк не равны шести независимым проверкам.", "",
                  "Покейсовые ответы: gitignored `data/analysis/compact_point_generation_dev_v2.jsonl`.",
                  "", "Воспроизведение:", "", "```bash",
                  ".venv/bin/python scripts/eval_compact_point_generation_dev_v2.py run",
                  ".venv/bin/python scripts/eval_compact_point_generation_dev_v2.py summarize",
                  "```", "", "SHA-256 входов:", "",
                  f"- `compact_trace`: `{prior.file_sha(compact.TRACE)}`",
                  f"- `reserve_packs`: `{prior.file_sha(prior.PACKS['reserve_full_part'])}`",
                  f"- `reserve_responses`: `{prior.file_sha(prior.TRACE)}`",
                  f"- `compact_responses`: `{prior.file_sha(TRACE)}`", ""])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run", "summarize"))
    parser.add_argument("--edition-dir", type=Path, default=ROOT / "data/law/2026-08-04")
    parser.add_argument("--documents-root", type=Path, default=ROOT / "data/raw/notices")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="T-lite-it-2.1")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if args.stage == "check":
        print(f"{len(paired_packs())} comparable compact dev packs")
    elif args.stage == "run":
        run(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
