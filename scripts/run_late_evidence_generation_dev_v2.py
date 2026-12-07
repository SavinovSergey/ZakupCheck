#!/usr/bin/env python3
"""Compare two frozen evidence packs on the same local generator, then score dev.

The run stage never opens gold labels. The summarize stage reads them only after
all model responses have been saved. Detailed traces stay in gitignored data/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate.llama_server import LlamaServerGenerator  # noqa: E402
from index.grounded_retrieval import RetrievalEvidence  # noqa: E402
from pipeline import GroundedArgumentPipeline  # noqa: E402
from schemas.corpus import Chunk  # noqa: E402
from schemas.grounded import ArgumentRequest  # noqa: E402
from validate.grounding import load_fragments  # noqa: E402

PACKS = {method: ROOT / f"data/analysis/late_evidence_packs_{method}_dev_v2.jsonl"
         for method in ("combined", "reserve_full_part")}
TRACE = ROOT / "data/analysis/late_evidence_generation_dev_v2.jsonl"
REPORT = ROOT / "evals/reports/late_evidence_generation_dev_v2.md"
CASES = ROOT / "data/analysis/simple_scenario_dev_gold_v2.jsonl"


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def paired_packs() -> list[tuple[dict, dict]]:
    first, second = (read_jsonl(PACKS[method]) for method in PACKS)
    if len(first) != 20 or len(second) != 20:
        raise ValueError("expected 20 frozen cases in each arm")
    pairs = list(zip(first, second, strict=True))
    if len({old["case_id"] for old, _ in pairs}) != 20:
        raise ValueError("duplicate case ID")
    for old, new in pairs:
        for field in ("case_id", "case_group_id", "split", "request", "fragments",
                      "frozen_retrieval_query"):
            if old[field] != new[field]:
                raise ValueError(f"different paired {field}: {old['case_id']}")
        if old["method"] != "combined" or new["method"] != "reserve_full_part":
            raise ValueError(f"wrong arm: {old['case_id']}")
        if old["retrieval"]["article_ids"] != new["retrieval"]["article_ids"]:
            raise ValueError(f"different article ranking: {old['case_id']}")
        if old["retrieval"]["scored_chunk_ids"] != new["retrieval"]["scored_chunk_ids"]:
            raise ValueError(f"different chunk ranking: {old['case_id']}")
        for pack in (old, new):
            evidence = pack["retrieval"]["evidence"]
            if (len(evidence) > 20 or pack["diagnostic_budget"]["estimated_tokens"] > 3000
                    or len({chunk["chunk_id"] for chunk in evidence}) != len(evidence)):
                raise ValueError(f"bad evidence budget: {pack['case_id']}/{pack['method']}")
    return pairs


class StaticRetriever:
    def __init__(self) -> None:
        self.evidence: RetrievalEvidence | None = None

    def retrieve(self, query: str) -> RetrievalEvidence:
        assert self.evidence is not None
        return self.evidence


def model_settings(args: argparse.Namespace) -> dict:
    return {"base_url": args.base_url, "model": args.model,
            "temperature": args.temperature, "max_tokens": args.max_tokens,
            "seed": args.seed, "thinking": args.thinking}


def existing_traces(settings: dict) -> dict[tuple[str, str], dict]:
    if not TRACE.exists():
        return {}
    rows = read_jsonl(TRACE)
    by_key = {}
    for row in rows:
        key = (row["case_id"], row["method"])
        if key in by_key or row["model_settings"] != settings:
            raise ValueError(f"existing trace cannot be reused: {key}")
        by_key[key] = row
    return by_key


def run(args: argparse.Namespace) -> None:
    pairs = paired_packs()
    selected = [pair for pair in pairs if args.case_id is None or pair[0]["case_id"] == args.case_id]
    if args.case_id and not selected:
        raise ValueError(f"unknown case ID: {args.case_id}")
    if args.limit is not None:
        selected = selected[:args.limit]
    settings = model_settings(args)
    previous = existing_traces(settings)
    if not selected:
        return
    generator = LlamaServerGenerator(
        base_url=args.base_url, model=args.model, temperature=args.temperature,
        max_tokens=args.max_tokens, timeout_seconds=args.timeout_seconds,
        seed=args.seed, enable_thinking=args.thinking,
    )
    retriever = StaticRetriever()
    pipeline = GroundedArgumentPipeline(
        edition_dir=args.edition_dir, documents_root=args.documents_root,
        retriever=retriever, generator=generator,
    )
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    for old, new in selected:
        request = ArgumentRequest.model_validate(old["request"])
        loaded = load_fragments(request, args.documents_root)
        frozen_fragments = {fragment["fragment_id"]: fragment for fragment in old["fragments"]}
        if len(loaded) != len(frozen_fragments) or any(
            fragment.spec.fragment_id not in frozen_fragments
            or hashlib.sha256(fragment.text.encode("utf-8")).hexdigest()
            != frozen_fragments[fragment.spec.fragment_id]["text_sha256"]
            for fragment in loaded
        ):
            raise ValueError(f"source fragments changed since materialization: {old['case_id']}")
        for pack in (old, new):
            key = (pack["case_id"], pack["method"])
            digest = sha(pack)
            prior = previous.get(key)
            if prior:
                if prior["pack_sha256"] != digest:
                    raise ValueError(f"pack changed since existing run: {key}")
                print(f"reused {key[0]} {key[1]}", flush=True)
                continue
            data = pack["retrieval"]
            retriever.evidence = RetrievalEvidence(
                article_ids=data["article_ids"],
                chunks=[Chunk.model_validate(chunk) for chunk in data["evidence"]],
                scored_chunk_ids=data["scored_chunk_ids"],
            )
            result, trace = pipeline.run(request)
            trace.update({"case_id": key[0], "method": key[1],
                          "pack_sha256": digest, "model_settings": settings})
            with TRACE.open("a", encoding="utf-8") as handle:
                handle.write(canonical(trace) + "\n")
            previous[key] = trace
            print(f"{key[0]} {key[1]}: {result.status} / "
                  f"{result.reason_code or 'remark'} / "
                  f"{trace['timings_ms'].get('generation', 0):.0f} ms", flush=True)


def gold_id(spec: dict) -> str:
    norm = f"44FZ:2026-08-04:art.{spec['article']}"
    if spec.get("part"):
        norm += f":ch.{spec['part']}"
    if spec.get("point"):
        norm += f":p.{spec['point']}"
    return norm


def matches_gold(selected: str | None, gold: set[str]) -> bool:
    if selected is None:
        return False
    return any(selected == norm or (
        norm.count(":") == 3 and selected.startswith(norm + ":p.")
    ) for norm in gold)


def summarize(args: argparse.Namespace) -> None:
    pairs = paired_packs()
    traces = existing_traces(model_settings(args))
    if set(traces) != {(pack["case_id"], pack["method"]) for pair in pairs for pack in pair}:
        raise ValueError(f"incomplete run: {len(traces)}/40 traces")
    labels = {row["case_id"]: row for row in read_jsonl(CASES)}
    argument_agreement = sum(
        old["request"]["complaint_argument"]
        == old["frozen_retrieval_query"].split("\nОспариваемое условие:", 1)[0].removeprefix("Довод участника: ")
        for old, _ in pairs
    )
    rows = []
    recovered_norms: list[tuple[str, str]] = []
    for old, new in pairs:
        case_id = old["case_id"]
        gold = {gold_id(spec) for spec in labels[case_id]["target"]["gold_norms"]}
        old_ids = {norm for chunk in old["retrieval"]["evidence"] for norm in chunk["norm_ids"]}
        new_ids = {norm for chunk in new["retrieval"]["evidence"] for norm in chunk["norm_ids"]}
        recovered_norms.extend((case_id, norm) for norm in gold if norm in new_ids - old_ids)
        row = {"case_id": case_id, "gold": gold}
        for pack in (old, new):
            method = pack["method"]
            trace = traces[case_id, method]
            if trace["pack_sha256"] != sha(pack):
                raise ValueError(f"pack changed since run: {case_id}/{method}")
            result = trace["result"]
            remark = result.get("remark") or {}
            selected = remark.get("norm_id")
            row[method] = {
                "status": result["status"], "reason": result.get("reason_code"),
                "selected": selected, "gold_selected": selected in gold if selected else False,
                "hierarchical_gold_selected": matches_gold(selected, gold),
                "gold_in_pack": bool(gold & {norm for chunk in pack["retrieval"]["evidence"]
                                              for norm in chunk["norm_ids"]}),
                "generation_ms": trace["timings_ms"].get("generation"),
                "remark": remark.get("remark_text"),
                "doc_quote": remark.get("doc_quote"),
                "norm_quote": remark.get("norm_quote"),
                "usage": trace.get("generation_metadata", {}).get("usage"),
            }
        rows.append(row)
    a = [row["combined"] for row in rows]
    b = [row["reserve_full_part"] for row in rows]
    def tally(values: list[dict], field: str) -> int:
        return sum(bool(item[field]) for item in values)
    won = [row["case_id"] for row in rows
           if row["reserve_full_part"]["hierarchical_gold_selected"]
           and not row["combined"]["hierarchical_gold_selected"]]
    lost = [row["case_id"] for row in rows
            if row["combined"]["hierarchical_gold_selected"]
            and not row["reserve_full_part"]["hierarchical_gold_selected"]]
    status_changed = [row["case_id"] for row in rows
                      if row["combined"]["status"] != row["reserve_full_part"]["status"]]
    selected_changed = [row["case_id"] for row in rows
                        if row["combined"]["selected"] != row["reserve_full_part"]["selected"]]
    quote_changed = [row["case_id"] for row in rows
                     if (row["combined"]["doc_quote"], row["combined"]["norm_quote"])
                     != (row["reserve_full_part"]["doc_quote"], row["reserve_full_part"]["norm_quote"])]
    prompt_tokens = {
        method: [row[method]["usage"]["prompt_tokens"] for row in rows
                 if row[method]["usage"] and "prompt_tokens" in row[method]["usage"]]
        for method in PACKS
    }
    recovered_selected = sum(matches_gold(traces[case_id, "reserve_full_part"]["result"]
                                          .get("remark", {}).get("norm_id"), {norm})
                             for case_id, norm in recovered_norms
                             if traces[case_id, "reserve_full_part"]["result"].get("remark"))
    new_packs = {new["case_id"]: new for _, new in pairs}
    recovered_chunks = [
        (next(i for i, chunk in enumerate(new_packs[case_id]["retrieval"]["evidence"], 1)
              if norm in chunk["norm_ids"]),
         next(chunk for chunk in new_packs[case_id]["retrieval"]["evidence"]
              if norm in chunk["norm_ids"]))
        for case_id, norm in recovered_norms
    ]
    recovered_chunk_ids = {chunk["chunk_id"] for _, chunk in recovered_chunks}
    recovered_positions = [position for position, _ in recovered_chunks]
    p4_claims = ["".join(fragment["text"] for fragment in new_packs[case_id]["fragments"]
                         if fragment["role"] == "claim")
                 for case_id, norm in recovered_norms if norm.endswith(":ch.2:p.4")]
    recovered_claim_lengths = [sum(len(fragment["text"])
                                   for fragment in new_packs[case_id]["fragments"]
                                   if fragment["role"] == "claim")
                               for case_id, _ in recovered_norms]
    lines = ["# Парная проверка генерации после резервирования полной части · dev v2", "",
             "Сравнение затрагивает только 20 кейсов, где `reserve_full_part` меняет "
             "контекст. Запрос, исходные фрагменты, рейтинг статей и top-20 чанков "
             "совпадают внутри каждой пары. Изменена только упаковка evidence. "
             "Остальные 109 аудированных кейсов имели одинаковый контекст и в генерацию не включены.", "",
             f"Один запуск локальной модели `{args.model}`; temperature={args.temperature}; "
             f"seed={args.seed}; max_tokens={args.max_tokens}; thinking={args.thinking}. "
             "Сервер: `--alias T-lite-it-2.1 --host 127.0.0.1 --port 8080 "
             "--threads 12 --ctx-size 8192 -ngl 0`.", "",
             f"Краткий аргумент в `pipeline_request` дословно совпадает с аргументом "
             f"замороженного retrieval query в {argument_agreement}/20 кейсах. "
             "Сравнение плеч остаётся парным, но абсолютное качество ответа "
             "не следует трактовать как оценку рабочего end-to-end pipeline.", "",
             "| Показатель на 20 кейсах | combined | reserve_full_part |", "|---|---:|---:|",
             f"| `remark` с прошедшими проверку цитатами | {sum(x['status']=='remark' for x in a)} | {sum(x['status']=='remark' for x in b)} |",
             f"| Выбрана gold-норма (часть или её дочерний пункт) | {tally(a, 'hierarchical_gold_selected')} | {tally(b, 'hierarchical_gold_selected')} |",
             f"| Выбрана точная gold-норма | {tally(a, 'gold_selected')} | {tally(b, 'gold_selected')} |",
             f"| Хотя бы одна точная gold-норма есть в evidence | {tally(a, 'gold_in_pack')} | {tally(b, 'gold_in_pack')} |",
             f"| Ошибка генерации/пайплайна | {sum(x['status']=='error' for x in a)} | {sum(x['status']=='error' for x in b)} |",
             "", f"Смена выбранной gold-нормы с учётом дочернего пункта: +{len(won)} / −{len(lost)} кейсов.", "",
             f"Между плечами изменились статус в {len(status_changed)}/20, выбранный "
             f"norm_id в {len(selected_changed)}/20, документальная или нормативная "
             f"цитата в {len(quote_changed)}/20 кейсах. Эти изменения сами по себе "
             "не означают улучшения. Порядок запуска всегда `combined`, затем "
             "`reserve_full_part`, поэтому время генерации не сравнивается.", "",
             f"Суммарные prompt tokens по ответам модели: "
             f"{sum(prompt_tokens['combined'])} (`combined`) и "
             f"{sum(prompt_tokens['reserve_full_part'])} (`reserve_full_part`).", "",
             f"Из {len(recovered_norms)} gold-норм, восстановленных именно упаковкой, "
             f"модель выбрала {recovered_selected} в варианте `reserve_full_part`.", "",
             f"Все восстановленные нормы представлены {len(recovered_chunk_ids)} полным чанком "
             f"части длиной {len(recovered_chunks[0][1]['text'])} символов, "
             f"стоящим на местах {min(recovered_positions)}–{max(recovered_positions)} "
             "в упакованном контексте. Позиция и объём могут затруднять выбор точного пункта; "
             "причинность без отдельного эксперимента с порядком не установлена.", "",
             f"Четыре кейса п. 4 ч. 2 ст. 42 имеют "
             f"{'одинаковый' if len(set(p4_claims)) == 1 else 'разный'} текст claim; "
             "их результаты нельзя считать четырьмя независимыми проверками поведения модели. "
             f"В двух других восстановленных кейсах длина claim всего "
             f"{min(recovered_claim_lengths)} и {sorted(recovered_claim_lengths)[1]} символов.", "",
             "| Кейс | Gold | combined: статус / выбранная норма | reserve: статус / выбранная норма |",
             "|---|---|---|---|"]
    for row in rows:
        def display(item: dict) -> str:
            norm = item["selected"] or item["reason"] or "—"
            return f"{item['status']} / `{norm}`"
        lines.append(f"| `{row['case_id']}` | "
                     f"{', '.join('`'+norm+'`' for norm in sorted(row['gold']))} | "
                     f"{display(row['combined'])} | {display(row['reserve_full_part'])} |")
    lines.extend(["", "## Вывод", "",
                  "На этом dev-наборе резерв полной части улучшил доступность нормы в "
                  "контексте, но не улучшил выбор gold-нормы моделью. В кейсе "
                  "`202600135205001793` он сменил воздержание на замечание по "
                  "`art.27:ch.6` вне gold; цитируемый отрывок относится к происхождению "
                  "товара, а довод — к КТРУ. В кейсе `202682203297000189` замечание "
                  "вне gold сменилось воздержанием. Рабочий pipeline пока не следует "
                  "переключать на это правило.", "",
                  "Следующий тест: глубже ранжировать точные пункты внутри уже выбранных "
                  "статей без реранкера и передавать генератору короткий фрагмент пункта. "
                  "Отдельный контроль порядка evidence проверит гипотезу, что длинная "
                  "полная часть на местах 11–13 теряется среди других норм.", "",
                  "`remark` подтверждает только наличие проверяемых цитат; "
                  "юридическую релевантность и полноту ответа он не доказывает. "
                  "Выбор точной gold-нормы — диагностическая метрика, а не оценка качества "
                  "формулировки. Повторяющиеся кейсы одной нормы не являются независимыми.", "",
                  "Подробные ответы и трассы находятся в gitignored "
                  "`data/analysis/late_evidence_generation_dev_v2.jsonl`.", "",
                  "Воспроизведение:", "", "```bash",
                  ".venv/bin/python scripts/materialize_late_evidence_packs_dev_v2.py --check",
                  ".venv/bin/python scripts/run_late_evidence_generation_dev_v2.py run",
                  ".venv/bin/python scripts/run_late_evidence_generation_dev_v2.py summarize",
                  "```", ""])
    if args.model_file:
        lines.extend([f"Файл модели: `{args.model_file}` · SHA-256 `{file_sha(args.model_file)}`.", ""])
    if args.llama_revision:
        lines.extend([f"llama.cpp revision: `{args.llama_revision}`.", ""])
    lines.extend(["SHA-256 входов и трассы:", ""])
    for method, path in PACKS.items():
        lines.append(f"- `{path.relative_to(ROOT)}`: `{file_sha(path)}`")
    lines.append(f"- `{CASES.relative_to(ROOT)}`: `{file_sha(CASES)}`")
    lines.append(f"- `{TRACE.relative_to(ROOT)}`: `{file_sha(TRACE)}`")
    lines.append("")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT} ({len(rows)} pairs)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run", "summarize"))
    parser.add_argument("--case-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--edition-dir", type=Path, default=ROOT / "data/law/2026-08-04")
    parser.add_argument("--documents-root", type=Path, default=ROOT / "data/raw/notices")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="T-lite-it-2.1")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--model-file", type=Path, help="optional local GGUF path for report SHA-256")
    parser.add_argument("--llama-revision", help="optional llama.cpp source commit for report")
    args = parser.parse_args()
    if args.stage == "check":
        print(f"{len(paired_packs())} comparable dev pairs")
    elif args.stage == "run":
        run(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
