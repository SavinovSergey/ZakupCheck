#!/usr/bin/env python3
"""Diagnostic generation: put the same full-part evidence first in the prompt.

Seven cases are chosen because the frozen reserve pack gained a gold norm.
Gold is used only for cohort selection and scoring, never for prompt assembly.
"""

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
from scripts import eval_parent_child_late_evidence_dev_v2 as late
from scripts import run_late_evidence_generation_dev_v2 as prior

TRACE = ROOT / "data/analysis/evidence_order_generation_dev_v2.jsonl"
REPORT = ROOT / "evals/reports/evidence_order_generation_dev_v2.md"
METHOD = "full_part_first"


def gained_cases() -> list[str]:
    state = json.loads(late.TRACE.read_text(encoding="utf-8"))
    late.verify_saved_state(state)
    old = {(row["case_id"], row["gold_norm_id"]): row for row in state["rows"]
           if row["variant"] == "argument_claim" and row["method"] == "combined"}
    gained = {row["case_id"] for row in state["rows"]
              if row["variant"] == "argument_claim" and row["method"] == "reserve_full_part"
              and row["budget_hit"] and not old[row["case_id"], row["gold_norm_id"]]["budget_hit"]}
    if len(gained) != 7:
        raise ValueError(f"frozen gained cohort changed: {len(gained)}")
    return sorted(gained)


def reordered_packs() -> list[tuple[dict, dict]]:
    wanted = set(gained_cases())
    reserve = prior.read_jsonl(prior.PACKS["reserve_full_part"])
    pairs = []
    for original in reserve:
        if original["case_id"] not in wanted:
            continue
        changed = json.loads(prior.canonical(original))
        changed["method"] = METHOD
        evidence = changed["retrieval"]["evidence"]
        full = [item for item in evidence if item["chunk_id"].startswith("full_part:")]
        if len(full) != 1:
            raise ValueError(f"expected one full part: {original['case_id']}")
        position = evidence.index(full[0]) + 1
        if position <= 1:
            raise ValueError("full part is already first")
        changed["retrieval"]["evidence"] = full + [item for item in evidence if item is not full[0]]
        if ({item["chunk_id"] for item in evidence}
                != {item["chunk_id"] for item in changed["retrieval"]["evidence"]}
                or changed["diagnostic_budget"] != original["diagnostic_budget"]
                or changed["request"] != original["request"]
                or changed["fragments"] != original["fragments"]
                or changed["retrieval"]["article_ids"] != original["retrieval"]["article_ids"]
                or changed["retrieval"]["scored_chunk_ids"] != original["retrieval"]["scored_chunk_ids"]):
            raise ValueError(f"reorder changed content: {original['case_id']}")
        pairs.append((original, changed))
    if {old["case_id"] for old, _ in pairs} != wanted:
        raise ValueError("missing gained case pack")
    return sorted(pairs, key=lambda pair: pair[0]["case_id"])


class StaticRetriever:
    evidence: RetrievalEvidence | None = None

    def retrieve(self, query: str) -> RetrievalEvidence:
        assert self.evidence is not None
        return self.evidence


def run(args: argparse.Namespace) -> None:
    pairs = reordered_packs()
    settings = prior.model_settings(args)
    existing = {row["case_id"]: row for row in prior.read_jsonl(TRACE)} if TRACE.exists() else {}
    baseline = prior.existing_traces(settings)
    if any((old["case_id"], "reserve_full_part") not in baseline for old, _ in pairs):
        raise ValueError("paired reserve responses missing")
    generator = LlamaServerGenerator(
        base_url=args.base_url, model=args.model, temperature=args.temperature,
        max_tokens=args.max_tokens, timeout_seconds=args.timeout_seconds,
        seed=args.seed, enable_thinking=args.thinking)
    retriever = StaticRetriever()
    pipeline = GroundedArgumentPipeline(
        edition_dir=args.edition_dir, documents_root=args.documents_root,
        retriever=retriever, generator=generator)
    for old, pack in pairs:
        case_id = pack["case_id"]
        digest = prior.sha(pack)
        if case_id in existing:
            if existing[case_id]["pack_sha256"] != digest or existing[case_id]["model_settings"] != settings:
                raise ValueError(f"saved response settings changed: {case_id}")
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
    pairs = reordered_packs()
    settings = prior.model_settings(args)
    old_traces = prior.existing_traces(settings)
    new_traces = {row["case_id"]: row for row in prior.read_jsonl(TRACE)}
    if len(new_traces) != len(pairs):
        raise ValueError("incomplete reordered generation trace")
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
                    "norm": norm, "gold": prior.matches_gold(norm, gold),
                    "norm_quote": remark.get("norm_quote")}
        original_info = result_info(first)
        reordered_info = result_info(second)
        full_pos = next(i for i, item in enumerate(old["retrieval"]["evidence"], 1)
                        if item["chunk_id"].startswith("full_part:"))
        rows.append((case_id, gold, full_pos, original_info, reordered_info))
    a = [row[3] for row in rows]
    b = [row[4] for row in rows]
    lines = ["# Влияние порядка evidence на генерацию · dev v2", "",
             "Семь кейсов выбраны потому, что прежний `reserve_full_part` добавил gold-норму в "
             "контекст по сравнению с `combined`. В новом плече тот же полный чанк части "
             "переставлен на первое место. Состав evidence, запрос, исходные фрагменты, "
             "рейтинг статей, top-20 и модель неизменны. Gold не использовался при перестановке. "
             "Это диагностический срез, а не оценка качества на 129 кейсах.", "",
             f"Модель `{args.model}`, temperature={args.temperature}, seed={args.seed}, "
             f"max_tokens={args.max_tokens}, thinking={args.thinking}.", "",
             "| На 7 кейсах | Полная часть на исходном месте | Полная часть первой |",
             "|---|---:|---:|",
             f"| Замечание с проверенными цитатами | {sum(x['status']=='remark' for x in a)} | {sum(x['status']=='remark' for x in b)} |",
             f"| Выбрана gold-норма | {sum(x['gold'] for x in a)} | {sum(x['gold'] for x in b)} |",
             f"| Воздержание | {sum(x['status']=='insufficient_evidence' for x in a)} | {sum(x['status']=='insufficient_evidence' for x in b)} |",
             "", "| Кейс | Gold | Исходное место части | Исходный ответ | Часть первой |",
             "|---|---|---:|---|---|"]
    for case_id, gold, position, first, second in rows:
        def display(item: dict) -> str:
            return f"{item['status']} / `{item['norm'] or item['reason'] or '—'}`"
        lines.append(f"| `{case_id}` | {', '.join('`'+norm+'`' for norm in sorted(gold))} "
                     f"| {position} | {display(first)} | {display(second)} |")
    lines.extend(["", "Покейсовые ответы: gitignored `data/analysis/evidence_order_generation_dev_v2.jsonl`.",
                  "", "Воспроизведение:", "", "```bash",
                  ".venv/bin/python scripts/eval_evidence_order_generation_dev_v2.py run",
                  ".venv/bin/python scripts/eval_evidence_order_generation_dev_v2.py summarize",
                  "```", "", "SHA-256 входов:", "",
                  f"- `reserve_packs`: `{prior.file_sha(prior.PACKS['reserve_full_part'])}`",
                  f"- `reserve_responses`: `{prior.file_sha(prior.TRACE)}`",
                  f"- `gold_labels`: `{prior.file_sha(prior.CASES)}`",
                  f"- `reordered_responses`: `{prior.file_sha(TRACE)}`", ""])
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
        pairs = reordered_packs()
        print(f"{len(pairs)} comparable reordered dev packs")
    elif args.stage == "run":
        run(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
