#!/usr/bin/env python3
"""Prompt-order control: move the complete short-point block before other evidence."""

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
from scripts import eval_compact_point_evidence_dev_v2 as compact_eval
from scripts import eval_compact_point_generation_dev_v2 as compact_gen
from scripts import eval_evidence_order_generation_dev_v2 as order
from scripts import run_late_evidence_generation_dev_v2 as prior

TRACE = ROOT / "data/analysis/compact_point_order_generation_dev_v2.jsonl"
REPORT = ROOT / "evals/reports/compact_point_order_generation_dev_v2.md"
METHOD = "compact_points_first"


def paired_packs() -> list[tuple[dict, dict]]:
    pairs = []
    for _, original in compact_gen.paired_packs():
        changed = json.loads(prior.canonical(original))
        changed["method"] = METHOD
        evidence = changed["retrieval"]["evidence"]
        points = [item for item in evidence if item["chunk_id"].startswith("exact_point:")]
        rest = [item for item in evidence if not item["chunk_id"].startswith("exact_point:")]
        if not points or evidence == points + rest:
            raise ValueError(f"compact points not movable: {original['case_id']}")
        changed["retrieval"]["evidence"] = points + rest
        if (changed["request"] != original["request"]
                or changed["fragments"] != original["fragments"]
                or changed["diagnostic_budget"] != original["diagnostic_budget"]
                or changed["retrieval"]["article_ids"] != original["retrieval"]["article_ids"]
                or changed["retrieval"]["scored_chunk_ids"] != original["retrieval"]["scored_chunk_ids"]
                or {item["chunk_id"] for item in changed["retrieval"]["evidence"]}
                != {item["chunk_id"] for item in original["retrieval"]["evidence"]}):
            raise ValueError(f"point order changed content: {original['case_id']}")
        pairs.append((original, changed))
    return pairs


def run(args: argparse.Namespace) -> None:
    pairs = paired_packs()
    settings = prior.model_settings(args)
    first = {row["case_id"]: row for row in prior.read_jsonl(compact_gen.TRACE)}
    existing = {row["case_id"]: row for row in prior.read_jsonl(TRACE)} if TRACE.exists() else {}
    if {old["case_id"] for old, _ in pairs} != set(first):
        raise ValueError("missing original compact responses")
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
                raise ValueError(f"saved reordered compact response differs: {case_id}")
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
    old_traces = {row["case_id"]: row for row in prior.read_jsonl(compact_gen.TRACE)}
    new_traces = {row["case_id"]: row for row in prior.read_jsonl(TRACE)}
    if len(new_traces) != len(pairs):
        raise ValueError("incomplete point-first responses")
    labels = {row["case_id"]: row for row in prior.read_jsonl(prior.CASES)}
    rows = []
    for old, pack in pairs:
        case_id = old["case_id"]
        first = old_traces[case_id]
        second = new_traces[case_id]
        if (first["pack_sha256"] != prior.sha(old)
                or second["pack_sha256"] != prior.sha(pack)
                or first["model_settings"] != settings
                or second["model_settings"] != settings):
            raise ValueError(f"saved point-order response differs: {case_id}")
        gold = {prior.gold_id(spec) for spec in labels[case_id]["target"]["gold_norms"]}
        def result_info(trace: dict) -> dict:
            result = trace["result"]
            remark = result.get("remark") or {}
            norm = remark.get("norm_id")
            return {"status": result["status"], "reason": result.get("reason_code"),
                    "norm": norm, "gold": prior.matches_gold(norm, gold)}
        rows.append((case_id, gold, result_info(first), result_info(second)))
    a = [row[2] for row in rows]
    b = [row[3] for row in rows]
    lines = ["# Порядок компактных пунктов в evidence · dev v2", "",
             "Сравнены те же шесть кейсов, где `compact_all` добавил gold-норму в "
             "диагностический контекст. Состав и текст evidence, запрос, исходные "
             "фрагменты, рейтинг статей, top-20 и модель одинаковы. Все короткие пункты "
             "выбранной части перемещены вместе в начало контекста в их прежнем локальном "
             "порядке. Gold не влияет на перестановку.", "",
             f"Модель `{args.model}`, temperature={args.temperature}, seed={args.seed}, "
             f"max_tokens={args.max_tokens}, thinking={args.thinking}.", "",
             "| На 6 кейсах | Пункты на исходных местах | Блок пунктов первым |",
             "|---|---:|---:|",
             f"| Замечание с проверенными цитатами | {sum(x['status']=='remark' for x in a)} | {sum(x['status']=='remark' for x in b)} |",
             f"| Выбрана gold-норма | {sum(x['gold'] for x in a)} | {sum(x['gold'] for x in b)} |",
             f"| Воздержание | {sum(x['status']=='insufficient_evidence' for x in a)} | {sum(x['status']=='insufficient_evidence' for x in b)} |",
             "", "| Кейс | Gold | Исходный ответ | Блок пунктов первым |",
             "|---|---|---|---|"]
    for case_id, gold, first, second in rows:
        def display(item: dict) -> str:
            return f"{item['status']} / `{item['norm'] or item['reason'] or '—'}`"
        lines.append(f"| `{case_id}` | {', '.join('`'+norm+'`' for norm in sorted(gold))} "
                     f"| {display(first)} | {display(second)} |")
    lines.extend(["", "Повторяющиеся кейсы п. 4 ч. 2 ст. 42 принадлежат одной группе. "
                  "Это диагностический срез, а не оценка качества на 129 кейсах.", "",
                  "Покейсовые ответы: gitignored `data/analysis/compact_point_order_generation_dev_v2.jsonl`.",
                  "", "Воспроизведение:", "", "```bash",
                  ".venv/bin/python scripts/eval_compact_point_order_generation_dev_v2.py run",
                  ".venv/bin/python scripts/eval_compact_point_order_generation_dev_v2.py summarize",
                  "```", "", "SHA-256 входов:", "",
                  f"- `compact_trace`: `{prior.file_sha(compact_eval.TRACE)}`",
                  f"- `compact_responses`: `{prior.file_sha(compact_gen.TRACE)}`",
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
        print(f"{len(paired_packs())} comparable compact order pairs")
    elif args.stage == "run":
        run(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
