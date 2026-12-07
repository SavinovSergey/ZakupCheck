#!/usr/bin/env python3
"""Materialize paired, source-checked evidence packs for the changed dev cases.

This is a diagnostic hand-off to a later generator comparison. The retrieval
order and the two packing rules come from frozen traces. Gold labels are never
read while constructing a pack; the trace's repeated per-label rows are used
only to recover identical case-level chunk ID lists.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import render_query
from index.chunking_roles import covered_fraction
from schemas.corpus import Chunk
from schemas.grounded import ArgumentRequest
from validate.grounding import load_fragments
from validate.quote_candidates import quote_candidates
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy
from scripts import eval_parent_child_late_evidence_dev_v2 as late

ANALYSIS = ROOT / "data/analysis"
NOTICES = ROOT / "data/raw/notices"
METHODS = ("combined", "reserve_full_part")
OUT = {method: ANALYSIS / f"late_evidence_packs_{method}_dev_v2.jsonl" for method in METHODS}
META = ANALYSIS / "late_evidence_packs_dev_v2.meta.json"
REPORT = ROOT / "evals/reports/late_evidence_packs_dev_v2.md"
EXPECTED_CASES = 20


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_text(value: str) -> str:
    return sha_bytes(value.encode("utf-8"))


def dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def pack_ids(state: dict) -> dict[tuple[str, str], dict]:
    """Deduplicate label rows without inspecting any gold field or metric."""
    packs: dict[tuple[str, str], dict] = {}
    counts: Counter[tuple[str, str]] = Counter()
    for row in state["rows"]:
        if row["variant"] != "argument_claim" or row["method"] not in METHODS:
            continue
        key = (row["case_id"], row["method"])
        item = {field: row[field] for field in
                ("case_id", "case_group_id", "variant", "method",
                 "selected_chunk_ids", "budget_chunk_ids", "packed_cost", "packed_count")}
        if key in packs and packs[key] != item:
            raise ValueError(f"different pack IDs within case: {key}")
        packs[key] = item
        counts[key] += 1
    case_ids = sorted({case_id for case_id, _ in packs})
    if len(case_ids) != 129 or set(packs) != {(case_id, method) for case_id in case_ids for method in METHODS}:
        raise ValueError("late-evidence trace lacks expected dev case/method pairs")
    if any(count < 1 for count in counts.values()):
        raise ValueError("empty label repetition in frozen trace")
    return packs


def checked_fragments(case: dict, request: ArgumentRequest) -> list[dict]:
    loaded = load_fragments(request, NOTICES)
    claims = [fragment for fragment in loaded if fragment.spec.role == "claim"]
    if not claims or any(not item.text.strip() or not quote_candidates(item.text) for item in claims):
        raise ValueError(f"missing usable source claim: {case['case_id']}")

    original_specs = []
    if case["source_cohort"] == "new_positive":
        original_specs = [case["input"]["notice_fragment"],
                          *case["input"].get("notice_context_fragments", [])]
        if len(original_specs) != len(loaded):
            raise ValueError(f"changed verified fragment set: {case['case_id']}")
        original_by_id = {spec["fragment_id"]: spec for spec in original_specs}
        if len(original_by_id) != len(original_specs):
            raise ValueError(f"duplicate verified fragment ID: {case['case_id']}")
    else:
        original_by_id = {}

    records = []
    for item in loaded:
        spec = item.spec
        source_text = item.source_path.read_text(encoding="utf-8")
        source_hash = sha_text(source_text)
        original = original_by_id.get(spec.fragment_id)
        if original_by_id and (original is None or any(
            original[field] != getattr(spec, field)
            for field in ("path", "role", "char_start", "char_end")
        ) or original["quote"] != item.text or original["source_sha256"] != source_hash):
            raise ValueError(f"verified source locator changed: {case['case_id']}/{spec.fragment_id}")
        records.append({**spec.model_dump(mode="json"), "text": item.text,
                        "text_sha256": sha_text(item.text), "source_sha256": source_hash})
    return records


def validate_frozen_ids(item: dict, chunks_by_id: dict, units: dict) -> tuple[list, list]:
    selected_ids, budget_ids = item["selected_chunk_ids"], item["budget_chunk_ids"]
    if (len(selected_ids) > base.MAX_CHUNKS or len(set(selected_ids)) != len(selected_ids)
            or len(budget_ids) > base.MAX_CHUNKS or len(set(budget_ids)) != len(budget_ids)):
        raise ValueError(f"invalid frozen IDs: {item['case_id']}/{item['method']}")
    selected = [late.source_chunk(chunk_id, chunks_by_id, units) for chunk_id in selected_ids]
    packed = [late.source_chunk(chunk_id, chunks_by_id, units) for chunk_id in budget_ids]
    if [chunk.chunk_id for chunk in selected if chunk.chunk_id in set(budget_ids)] != budget_ids:
        raise ValueError(f"budget order not a subsequence of top20: {item['case_id']}/{item['method']}")
    expected = (base.budget_pack(selected) if item["method"] == "combined"
                else late.reserve_full_part(selected)[1])
    if [chunk.chunk_id for chunk in expected] != budget_ids:
        raise ValueError(f"packing rule differs from frozen trace: {item['case_id']}/{item['method']}")
    cost = sum(map(late.cost, packed))
    if (cost != item["packed_cost"] or len(packed) != item["packed_count"]
            or cost > base.TOKEN_BUDGET):
        raise ValueError(f"frozen context limit differs: {item['case_id']}/{item['method']}")
    return selected, packed


def materialize() -> tuple[dict[str, list[dict]], dict]:
    state = json.loads(late.TRACE.read_text(encoding="utf-8"))
    late.verify_saved_state(state)
    # Original frozen cases supply the request. The audited overlay changes
    # labels only; late.verify_saved_state checks its SHA without using labels
    # to choose or build a pack here.
    queries, frozen_cases, article_trace, chunks, units, frozen_meta = base.load_inputs(hierarchy.input_args())
    by_case = {row["case_id"]: row for row in frozen_cases}
    by_query = {row["case_id"]: row for row in queries}
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if len(chunks_by_id) != len(chunks):
        raise ValueError("duplicate corpus chunk ID")
    packs = pack_ids(state)
    changed = sorted(case_id for case_id in by_case
                     if (case_id, "combined") in packs
                     and packs[case_id, "combined"]["budget_chunk_ids"]
                     != packs[case_id, "reserve_full_part"]["budget_chunk_ids"])
    if len(changed) != EXPECTED_CASES:
        raise ValueError(f"expected {EXPECTED_CASES} changed cases, got {len(changed)}")

    output = {method: [] for method in METHODS}
    source_files: dict[str, str] = {}
    for case_id in changed:
        case = by_case[case_id]
        query = by_query[case_id]
        request = ArgumentRequest.model_validate(case["pipeline_request"])
        if (case["split"] != "dev" or request.edition_id != "2026-08-04"
                or case["case_group_id"] != query["case_group_id"]):
            raise ValueError(f"case/query/request mismatch: {case_id}")
        fragments = checked_fragments(case, request)
        claim_texts = [item["text"] for item in sorted(
            (item for item in fragments if item["role"] == "claim"),
            key=lambda item: (str((NOTICES / item["path"]).resolve()), item["char_start"]))]
        rebuilt_query, truncated = render_query(query["blind"], claim_texts)
        if rebuilt_query != query["blind_query"] or truncated != query["blind_truncated"]:
            raise ValueError(f"frozen blind query differs from source claim: {case_id}")
        for item in fragments:
            old = source_files.setdefault(item["path"], item["source_sha256"])
            if old != item["source_sha256"]:
                raise ValueError(f"source hash inconsistent across cases: {item['path']}")
        article_ids = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD][:10]
        for method in METHODS:
            item = packs[case_id, method]
            if item["case_group_id"] != case["case_group_id"]:
                raise ValueError(f"case group differs in late trace: {case_id}")
            selected, packed = validate_frozen_ids(item, chunks_by_id, units)
            if any(chunk.edition_id != request.edition_id for chunk in packed):
                raise ValueError(f"evidence edition differs from request: {case_id}")
            output[method].append({
                "schema_version": 1,
                "case_id": case_id,
                "case_group_id": case["case_group_id"],
                "split": "dev",
                "method": method,
                "retrieval_query_variant": "argument_claim",
                "frozen_retrieval_query": rebuilt_query,
                "request": request.model_dump(mode="json"),
                "fragments": fragments,
                "retrieval": {"article_ids": article_ids,
                              "scored_chunk_ids": [chunk.chunk_id for chunk in selected],
                              "evidence": [chunk.model_dump(mode="json") for chunk in packed]},
                "diagnostic_budget": {"max_chunks": base.MAX_CHUNKS,
                                      "estimated_tokens": sum(map(late.cost, packed)),
                                      "max_estimated_tokens": base.TOKEN_BUDGET,
                                      "estimator": "ceil(characters/3)"},
            })

    if any(len(rows) != EXPECTED_CASES for rows in output.values()):
        raise ValueError("paired pack count changed")
    for old, new in zip(output["combined"], output["reserve_full_part"], strict=True):
        if (old["case_id"] != new["case_id"] or old["request"] != new["request"]
                or old["fragments"] != new["fragments"]
                or old["frozen_retrieval_query"] != new["frozen_retrieval_query"]
                or old["retrieval"]["scored_chunk_ids"] != new["retrieval"]["scored_chunk_ids"]
                or old["retrieval"]["evidence"] == new["retrieval"]["evidence"]):
            raise ValueError(f"paired packs are not comparable: {old['case_id']}")

    meta = {
        "schema_version": 1, "split": "dev", "query_variant": "argument_claim",
        "methods": list(METHODS), "changed_cases": changed,
        "source_files_sha256": dict(sorted(source_files.items())),
        "inputs_sha256": {**frozen_meta["input_sha256"],
                          "audited_cases": state["meta"]["audited_cases_sha256"],
                          "late_evidence_trace": base.sha256(late.TRACE)},
        "budget": {"max_chunks": base.MAX_CHUNKS,
                   "max_estimated_tokens": base.TOKEN_BUDGET,
                   "estimator": "ceil(characters/3)"},
    }
    return output, meta


def output_bytes(rows: list[dict]) -> bytes:
    return ("\n".join(dump(item) for item in rows) + "\n").encode("utf-8")


def gold_summary(rows: dict[str, list[dict]]) -> dict:
    """Use audited gold after pack construction, solely for report diagnostics."""
    _, cases, _, _, units, _ = v2.load_audited(hierarchy.input_args())
    cases_by_id = {case["case_id"]: case for case in cases}
    removed_ids: set[str] = set()
    added_ids: set[str] = set()
    removed_count = added_count = labels = retained = gained = lost = 0
    coverage_losses = []
    for old, new in zip(rows["combined"], rows["reserve_full_part"], strict=True):
        case_id = old["case_id"]
        old_chunks = [Chunk.model_validate(item) for item in old["retrieval"]["evidence"]]
        new_chunks = [Chunk.model_validate(item) for item in new["retrieval"]["evidence"]]
        old_by_id = {chunk.chunk_id: chunk for chunk in old_chunks}
        new_by_id = {chunk.chunk_id: chunk for chunk in new_chunks}
        removed = old_by_id.keys() - new_by_id.keys()
        added = new_by_id.keys() - old_by_id.keys()
        removed_count += len(removed)
        added_count += len(added)
        removed_ids.update(removed)
        added_ids.update(added)
        gold = base.resolved_gold_units(cases_by_id[case_id], units)
        if base.gold_cohort(gold) != "all_specific":
            raise ValueError(f"changed pack is outside exact-norm cohort: {case_id}")
        for unit in gold:
            labels += 1
            old_hit = any(base.is_match(unit, chunk, units) for chunk in old_chunks)
            new_hit = any(base.is_match(unit, chunk, units) for chunk in new_chunks)
            gained += not old_hit and new_hit
            lost += old_hit and not new_hit
            if old_hit and new_hit:
                retained += 1
                old_coverage = covered_fraction(old_chunks, (unit.char_start, unit.char_end))
                new_coverage = covered_fraction(new_chunks, (unit.char_start, unit.char_end))
                if new_coverage + 1e-12 < old_coverage:
                    coverage_losses.append({"case_id": case_id, "norm_id": unit.norm_id,
                                            "old": old_coverage, "new": new_coverage,
                                            "removed_matching_chunk_ids": sorted(
                                                chunk_id for chunk_id in removed
                                                if unit.norm_id in old_by_id[chunk_id].norm_ids)})
    return {"labels": labels, "retained_hits": retained, "gained_hits": gained,
            "lost_hits": lost, "removed_count": removed_count,
            "added_count": added_count, "unique_removed": len(removed_ids),
            "unique_added": len(added_ids), "coverage_losses": coverage_losses}


def report_text(rows: dict[str, list[dict]], meta: dict, hashes: dict[str, str]) -> str:
    old, new = rows["combined"], rows["reserve_full_part"]
    effects = gold_summary(rows)
    old_count = sum(len(item["retrieval"]["evidence"]) for item in old)
    new_count = sum(len(item["retrieval"]["evidence"]) for item in new)
    old_cost = sum(item["diagnostic_budget"]["estimated_tokens"] for item in old)
    new_cost = sum(item["diagnostic_budget"]["estimated_tokens"] for item in new)
    old_full = sum(any(chunk["chunk_id"].startswith("full_part:") for chunk in item["retrieval"]["evidence"])
                   for item in old)
    new_full = sum(any(chunk["chunk_id"].startswith("full_part:") for chunk in item["retrieval"]["evidence"])
                   for item in new)
    lines = [
        "# Парные пакеты evidence для проверки генератора · dev v2", "",
        "Материализованы 20 кейсов, где `reserve_full_part` изменил упакованный контекст "
        "по сравнению с `combined`. В обоих плечах совпадают ID кейсов, запрос генератору, "
        "исходные claim/context-фрагменты, порядок top-10 статей и top-20 чанков. "
        "Меняется только упаковка evidence. Gold не влияет на отбор или сборку пакетов.", "",
        "| Метод | Пакетов | Элементов evidence всего | Сумма оценочных токенов | Полная часть в пакете |",
        "|---|---:|---:|---:|---:|",
        f"| `combined` | {len(old)} | {old_count} | {old_cost} | {old_full} |",
        f"| `reserve_full_part` | {len(new)} | {new_count} | {new_cost} | {new_full} |", "",
        "## Вытеснение и покрытие", "",
        f"В 20 парах зафиксировано {effects['removed_count']} вытеснение чанка "
        f"({effects['unique_removed']} уникальных ID), добавлено {effects['added_count']} "
        f"({effects['unique_added']} уникальных ID). Среди {effects['labels']} точных gold-норм "
        f"получено +{effects['gained_hits']} / −{effects['lost_hits']} бинарных попаданий; "
        f"{effects['retained_hits']} попадания сохранены в обоих пакетах.", "",
        "Проверка текстового покрытия сохранённых попаданий:", "",
    ]
    if effects["coverage_losses"]:
        lines.extend(["| Кейс | Gold-норма | Покрытие combined → reserve | Вытесненный чанк нормы |",
                      "|---|---|---:|---|"])
        for item in effects["coverage_losses"]:
            norm = item["norm_id"].removeprefix("44FZ:2026-08-04:")
            lines.append(f"| `{item['case_id']}` | `{norm}` | "
                         f"{item['old']:.3f} → {item['new']:.3f} | "
                         f"`{', '.join(item['removed_matching_chunk_ids'])}` |")
        lines.extend(["", "Бинарное попадание этого случая сохраняется за счёт другого чанка "
                      "той же нормы; снижение покрытия может влиять на пригодность цитаты.", ""])
    else:
        lines.extend(["Снижения покрытия нет.", ""])
    lines.extend([
        "Для каждого пакета проверены исходные SHA-256, точные ID и тексты чанков корпуса, "
        "воспроизведение обоих алгоритмов упаковки и лимит 20/3000 (`ceil(символы/3)`). "
        "Claim-фрагменты перечитаны из файлов извещения, сопоставлены с верифицированными "
        "локаторами там, где они есть, и проверены на наличие кандидатов для цитаты. "
        "Замороженный retrieval query восстановлен из source claim; `pipeline_request.complaint_argument` "
        "остаётся отдельным кратким входом генератора.", "",
        "Артефакты содержат `request`, `fragments` с текстом и SHA, а также `retrieval.evidence` "
        "с полными объектами `Chunk`. Они находятся в gitignored `data/analysis/`:", "",
    ])
    for method in METHODS:
        lines.append(f"- `{OUT[method].relative_to(ROOT)}` · SHA-256 `{hashes[method]}`")
    lines.extend([f"- `{META.relative_to(ROOT)}` · SHA-256 `{hashes['meta']}`", "",
                  "Входные SHA-256:", ""])
    for name, digest in meta["inputs_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.extend(["", "Повторная проверка:", "",
                  "```bash", ".venv/bin/python scripts/materialize_late_evidence_packs_dev_v2.py --check",
                  "```", "", "Генерация ответов и проверка их качества здесь не выполнялись.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Rebuild in memory and compare exact saved bytes")
    args = parser.parse_args()
    rows, meta = materialize()
    payloads = {method: output_bytes(rows[method]) for method in METHODS}
    meta_bytes = (json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    hashes = {method: sha_bytes(payloads[method]) for method in METHODS}
    hashes["meta"] = sha_bytes(meta_bytes)
    if args.check:
        for method in METHODS:
            if OUT[method].read_bytes() != payloads[method]:
                raise ValueError(f"saved evidence pack differs: {OUT[method]}")
        if META.read_bytes() != meta_bytes:
            raise ValueError("saved evidence pack meta differs")
        if REPORT.read_text(encoding="utf-8") != report_text(rows, meta, hashes):
            raise ValueError("saved evidence pack report differs")
        print("paired evidence packs reproducible")
        return
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        OUT[method].write_bytes(payloads[method])
    META.write_bytes(meta_bytes)
    REPORT.write_text(report_text(rows, meta, hashes), encoding="utf-8")
    print(f"wrote {REPORT} and {len(rows['combined'])} paired evidence packs")


if __name__ == "__main__":
    main()
