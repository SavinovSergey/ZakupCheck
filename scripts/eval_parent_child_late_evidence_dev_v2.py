#!/usr/bin/env python3
"""Compare late evidence packing policies on the frozen dev-v2 hierarchy trace.

This is a downstream context-packing ablation. Article and chunk rankings come
from parent_child_evidence_dev_gold_v2.json, and no gold labels enter selection.
All evidence text and spans are taken from the frozen law corpus.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.chunking_roles import covered_fraction
from index.error_analysis import paired_group_bootstrap
from schemas.corpus import Chunk
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

TRACE = hierarchy.ANALYSIS / "parent_child_late_evidence_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/parent_child_late_evidence_dev_gold_v2.md"
METHODS = ("combined", "late_upgrade_or_points", "reserve_full_part")


def cost(chunk: Chunk) -> int:
    return max(1, math.ceil(len(chunk.text) / 3))


def source_chunk(chunk_id: str, chunks_by_id: dict[str, Chunk], units: dict) -> Chunk:
    if chunk_id.startswith("full_part:"):
        part = chunk_id.removeprefix("full_part:")
        result = evidence.full_part_evidence(part, units)
        if result is None:
            raise ValueError(f"not an eligible complete part: {part}")
        return result
    return chunks_by_id[chunk_id]


def first_eligible_parent(ranked: list[Chunk], units: dict) -> tuple[str, Chunk] | None:
    for chunk in ranked:
        parent = hierarchy.parent_id(chunk, units)
        part = evidence.full_part_evidence(parent, units)
        if part is not None:
            return parent, part
    return None


def late_upgrade_or_points(ranked: list[Chunk], units: dict) -> tuple[list[Chunk], list[Chunk]]:
    """Pack exact points first; upgrade their part only when the delta fits.

    If the full part is too expensive, keep its original short source chunks.
    Only the first eligible retrieved part is considered, matching the prior
    expansion rule. No evictions of earlier ranked evidence occur.
    """
    selected = list(ranked[:base.MAX_CHUNKS])
    packed = base.budget_pack(selected)
    candidate = first_eligible_parent(selected, units)
    if candidate is None:
        return selected, packed
    parent, full = candidate
    covered = [chunk for chunk in packed if hierarchy.parent_id(chunk, units) == parent]
    if not covered:
        return selected, packed
    if any(chunk.char_start < full.char_start or chunk.char_end > full.char_end for chunk in covered):
        raise ValueError("full part would not cover packed source chunks")
    incremental_cost = cost(full) - sum(map(cost, covered))
    if sum(map(cost, packed)) + incremental_cost > base.TOKEN_BUDGET:
        return selected, packed
    packed_ids = {chunk.chunk_id for chunk in covered}
    first_packed = next(i for i, chunk in enumerate(packed) if chunk.chunk_id in packed_ids)
    packed = [chunk for chunk in packed if chunk.chunk_id not in packed_ids]
    packed.insert(first_packed, full)
    selected_ids = {chunk.chunk_id for chunk in selected
                    if hierarchy.parent_id(chunk, units) == parent}
    first_selected = next(i for i, chunk in enumerate(selected)
                          if chunk.chunk_id in selected_ids)
    selected = [chunk for chunk in selected if chunk.chunk_id not in selected_ids]
    selected.insert(first_selected, full)
    if len(packed) > base.MAX_CHUNKS or sum(map(cost, packed)) > base.TOKEN_BUDGET:
        raise ValueError("late upgrade exceeded context limits")
    return selected, packed


def reserve_full_part(expanded_top20: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """Reserve capacity for the first full part, then greedily fill the rest.

    This tests the tradeoff of treating a complete part as one indivisible
    high-value evidence unit. It may evict better-ranked unrelated chunks.
    """
    selected = expanded_top20[:base.MAX_CHUNKS]
    full = next((chunk for chunk in selected if chunk.chunk_id.startswith("full_part:")), None)
    if full is None:
        return selected, base.budget_pack(selected)
    if cost(full) > base.TOKEN_BUDGET:
        raise ValueError("selected full part alone exceeds token budget")
    remaining = base.TOKEN_BUDGET - cost(full)
    chosen = {full.chunk_id}
    for chunk in selected:
        if chunk.chunk_id == full.chunk_id:
            continue
        if cost(chunk) <= remaining:
            chosen.add(chunk.chunk_id)
            remaining -= cost(chunk)
    packed = [chunk for chunk in selected if chunk.chunk_id in chosen]
    if len(packed) > base.MAX_CHUNKS or sum(map(cost, packed)) > base.TOKEN_BUDGET:
        raise ValueError("reserved full part exceeded context limits")
    return selected, packed


def label_row(case: dict, gold, variant: str, method: str, selected: list[Chunk],
              packed: list[Chunk], units: dict) -> dict:
    return {
        "case_id": case["case_id"], "case_group_id": case["case_group_id"],
        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
        "variant": variant, "method": method,
        "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
        "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
        "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
        "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
        "packed_cost": sum(map(cost, packed)),
        "packed_count": len(packed),
        "full_part_packed": any(chunk.chunk_id.startswith("full_part:") for chunk in packed),
    }


def evaluate() -> dict:
    _, cases, _, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    previous = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(json.loads(hierarchy.TRACE.read_text(encoding="utf-8")))
    if (previous["meta"]["input_sha256"] != meta["input_sha256"]
            or previous["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]
            or previous["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)):
        raise ValueError("frozen evidence trace differs from current corpus, queries, or article ranks")
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if len(chunks_by_id) != len(chunks):
        raise ValueError("duplicate corpus chunk ID")
    by_case = {case["case_id"]: case for case in cases}
    primary = {case_id: base.resolved_gold_units(case, units) for case_id, case in by_case.items()}
    primary = {case_id: gold for case_id, gold in primary.items()
               if base.gold_cohort(gold) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev-v2 cohort changed")
    frozen = {(row["case_id"], row["variant"], row["method"], row["gold_norm_id"]): row
              for row in previous["rows"] if row["case_id"] in primary
              and row["method"] in ("reference_bridge", "combined")}
    rows = []
    for case_id in sorted(primary):
        for variant in hierarchy.VARIANTS:
            exemplar = primary[case_id][0].norm_id
            direct_ref = frozen[(case_id, variant, "reference_bridge", exemplar)]
            combined_ref = frozen[(case_id, variant, "combined", exemplar)]
            direct = [source_chunk(chunk_id, chunks_by_id, units)
                      for chunk_id in direct_ref["selected_chunk_ids"]]
            expanded = [source_chunk(chunk_id, chunks_by_id, units)
                        for chunk_id in combined_ref["selected_chunk_ids"]]
            baseline_packed = base.budget_pack(expanded)
            if [chunk.chunk_id for chunk in baseline_packed] != combined_ref["budget_chunk_ids"]:
                raise ValueError(f"budget baseline differs: {case_id}/{variant}")
            late_selected, late_packed = late_upgrade_or_points(direct, units)
            reserve_selected, reserve_packed = reserve_full_part(expanded)
            methods = {
                "combined": (expanded, baseline_packed),
                "late_upgrade_or_points": (late_selected, late_packed),
                "reserve_full_part": (reserve_selected, reserve_packed),
            }
            for gold in primary[case_id]:
                for method, (selected, packed) in methods.items():
                    row = label_row(by_case[case_id], gold, variant, method,
                                    selected, packed, units)
                    if method == "combined":
                        reference = frozen[(case_id, variant, method, gold.norm_id)]
                        for field in ("top20_hit", "budget_hit", "strict_budget_hit",
                                      "coverage_budget", "selected_chunk_ids", "budget_chunk_ids"):
                            if row[field] != reference[field]:
                                raise ValueError(f"label baseline differs: {case_id}/{variant}/{gold.norm_id}/{field}")
                    rows.append(row)
    if len(rows) != 164 * len(hierarchy.VARIANTS) * len(METHODS):
        raise ValueError("incomplete context-packing experiment")
    return {
        "meta": {
            "schema_version": 1, "split": "dev", "gold_version": "claim_specific_dev_v2",
            "input_sha256": meta["input_sha256"],
            "audited_cases_sha256": meta["audited_cases_sha256"],
            "evidence_trace_sha256": base.sha256(evidence.TRACE),
            "max_chunks": base.MAX_CHUNKS, "token_budget": base.TOKEN_BUDGET,
            "token_estimator": "ceil(characters/3)", "methods": list(METHODS),
            "query_variants": list(hierarchy.VARIANTS),
        }, "rows": rows,
    }


def verify_saved_state(state: dict) -> None:
    _, _, _, _, _, meta = v2.load_audited(hierarchy.input_args())
    hierarchy.verify_saved_state(json.loads(hierarchy.TRACE.read_text(encoding="utf-8")))
    saved = state["meta"]
    if (saved["input_sha256"] != meta["input_sha256"]
            or saved["audited_cases_sha256"] != meta["audited_cases_sha256"]
            or saved["evidence_trace_sha256"] != base.sha256(evidence.TRACE)
            or saved["max_chunks"] != base.MAX_CHUNKS
            or saved["token_budget"] != base.TOKEN_BUDGET):
        raise ValueError("saved late-evidence trace differs from frozen inputs or budget")


def render_report(state: dict) -> str:
    rows = state["rows"]
    groups = {(variant, method): [row for row in rows
                                  if row["variant"] == variant and row["method"] == method]
              for variant in hierarchy.VARIANTS for method in METHODS}
    if any(len(group) != 164 for group in groups.values()):
        raise ValueError("incomplete late-evidence trace")
    lines = [
        "# Позднее раскрытие части и упаковка контекста · dev gold v2", "",
        "Сравнение после **зафиксированного** ранжирования статей и чанков: 129 кейсов, "
        "164 gold-нормы части/пункта. Использованы исходные `reference_bridge` и `combined` "
        "top-20 из трассы предыдущего опыта; dense, BM25 и статью не пересчитывали. "
        "Gold не участвует в отборе контекста. Бюджет во всех вариантах: до 20 элементов "
        "и 3000 условных токенов (`ceil(символы/3)`).", "",
        "- `combined`: прежняя ранняя замена дочерних чанков первой подходящей части её полным текстом, "
        "затем жадная упаковка. Воспроизведены `selected_chunk_ids`, `budget_chunk_ids`, "
        "метрики и покрытие каждой метки.",
        "- `late_upgrade_or_points`: сначала пакуются исходные короткие чанки `reference_bridge`; "
        "полный текст первой подходящей части заменяет их лишь если дополнительная стоимость "
        "помещается. Иначе остаются исходные пункты с точными ID и текстом.",
        "- `reserve_full_part`: для первого полного текста части в `combined` заранее резервируется "
        "его стоимость, затем остальные ранжированные чанки пакуются жадно. Это проверяет цену "
        "вытеснения более ранних фрагментов ради полной части.", "",
        "| Запрос | Упаковка | Норм @20 | Норм в бюджете | Все нормы кейса | Строгий ID | Среднее покрытие |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for variant in hierarchy.VARIANTS:
        for method in METHODS:
            item = hierarchy.summary(groups[(variant, method)])
            lines.append(f"| `{variant}` | `{method}` | {item['top20']}/164 | {item['budget']}/164 | "
                         f"{item['all_cases']}/129 | {item['strict']}/164 | {item['mean_coverage']:.3f} |")
    baseline = {(row["case_id"], row["gold_norm_id"]): row
                for row in groups[("argument_claim", "combined")]}
    baseline_by_case = defaultdict(list)
    for row in baseline.values():
        baseline_by_case[row["case_id"]].append(row)
    case_ids = sorted(baseline_by_case)
    group_ids = [baseline_by_case[case_id][0]["case_group_id"] for case_id in case_ids]
    old = [statistics.mean(row["budget_hit"] for row in baseline_by_case[case_id])
           for case_id in case_ids]
    lines.extend(["", "## Парная оценка · argument + claim", "",
                  "95% ДИ: bootstrap по группам кейсов, изменение средней доли найденных норм на кейс.", "",
                  "| Упаковка | Вернулось / потерялось | Разница и 95% ДИ | Полные части в бюджете, кейсы |",
                  "|---|---:|---:|---:|"])
    for method in METHODS:
        sample = groups[("argument_claim", method)]
        full_cases = {row["case_id"] for row in sample if row["full_part_packed"]}
        if method == "combined":
            lines.append(f"| `{method}` | — | — | {len(full_cases)}/129 |")
            continue
        by_case = defaultdict(list)
        for row in sample:
            by_case[row["case_id"]].append(row)
        new = [statistics.mean(row["budget_hit"] for row in by_case[case_id])
               for case_id in case_ids]
        ci = paired_group_bootstrap(old, new, group_ids, samples=5000, seed=20261202)
        won = sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                  for row in sample)
        lost = sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                   for row in sample)
        lines.append(f"| `{method}` | +{won} / −{lost} | {ci.mean_delta:+.3f} "
                     f"[{ci.low:+.3f}; {ci.high:+.3f}] | {len(full_cases)}/129 |")
    baseline_losses = [row for row in groups[("argument_claim", "combined")]
                       if row["top20_hit"] and not row["budget_hit"]]
    if len(baseline_losses) != 7:
        raise ValueError("known seven baseline budget losses changed")
    new_lookup = {(row["case_id"], row["gold_norm_id"], row["method"]): row
                  for row in rows if row["variant"] == "argument_claim"}
    lines.extend(["", "## Семь потерь между top-20 и бюджетом", "",
                  "Все семь относятся к ч. 2 ст. 42. `Да` означает попадание нормы в 3000 токенов; "
                  "покрытие — доля исходного span нормы, реально присутствующая в контексте.", "",
                  "| Кейс | Gold-норма | Позднее раскрытие: hit / строгий ID / покрытие | Резерв части: hit / строгий ID / покрытие |",
                  "|---|---|---:|---:|"])
    for old_row in baseline_losses:
        key = (old_row["case_id"], old_row["gold_norm_id"])
        cells = []
        for method in METHODS[1:]:
            row = new_lookup[(*key, method)]
            cells.append(f"{'да' if row['budget_hit'] else 'нет'} / "
                         f"{'да' if row['strict_budget_hit'] else 'нет'} / "
                         f"{row['coverage_budget']:.2f}")
        norm = old_row["gold_norm_id"].split("44FZ:2026-08-04:")[-1]
        lines.append(f"| `{old_row['case_id']}` | `{norm}` | {cells[0]} | {cells[1]} |")
    original_by_case = {row["case_id"]: row for row in groups[("argument_claim", "combined")]}
    reserved_by_case = {row["case_id"]: row for row in groups[("argument_claim", "reserve_full_part")]}
    packing_changes = [
        (set(original_by_case[case_id]["budget_chunk_ids"])
         - set(reserved_by_case[case_id]["budget_chunk_ids"]),
         set(reserved_by_case[case_id]["budget_chunk_ids"])
         - set(original_by_case[case_id]["budget_chunk_ids"]))
        for case_id in original_by_case
    ]
    changed_cases = sum(bool(removed or added) for removed, added in packing_changes)
    removed_chunks = sum(len(removed) for removed, _ in packing_changes)
    added_chunks = sum(len(added) for _, added in packing_changes)
    lines.extend(["", "## Ограничения и решение", "",
                  "Резервирование достигает 84/164 — ровно потолка исходного `combined` top-20, "
                  "так что оно устраняет только семь потерь бюджета и не исправляет ранжирование. "
                  f"Упаковка меняется в {changed_cases} кейсах: вытеснено {removed_chunks} "
                  f"коротких чанков, добавлено {added_chunks} блоков/чанков. "
                  "Среди этих вытеснений нет gold-потерь на dev, но полезные для генератора "
                  "фрагменты могли исчезнуть; качество итоговых ответов не измерялось. "
                  "Все семь выигрышей относятся к одной части ст. 42, четыре — к повторениям её п. 4. "
                  "Поэтому интервал bootstrap не является независимым подтверждением переноса на другие нормы. "
                  "`late_upgrade_or_points` сохраняет точные короткие нормы, но если нужный пункт "
                  "не был в исходных top-20, такой fallback его не извлечёт; кроме того, потеря "
                  "полной части сокращает охват дочерних пунктов. "
                  "Метрика иерархического попадания части через пункт дополняется строгим ID и "
                  "покрытием полного исходного текста. Это диагностический опыт, без изменения "
                  "рабочего pipeline или выбора по holdout. Бюджет во всех вариантах прежний; "
                  "правило резерва предложено после анализа ошибок на том же dev.", "",
                  "## Воспроизведение", "", "```bash",
                  ".venv/bin/python scripts/eval_parent_child_late_evidence_dev_v2.py",
                  ".venv/bin/python scripts/eval_parent_child_late_evidence_dev_v2.py --report-only",
                  "```", "", "Подробная трасса: gitignored "
                  "`data/analysis/parent_child_late_evidence_dev_gold_v2.json`. SHA-256 входов:", ""])
    for name, digest in state["meta"]["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.extend([f"- `audited_cases`: `{state['meta']['audited_cases_sha256']}`",
                  f"- `evidence_trace`: `{state['meta']['evidence_trace_sha256']}`", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        state = json.loads(TRACE.read_text(encoding="utf-8"))
        verify_saved_state(state)
    else:
        state = evaluate()
        TRACE.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(render_report(state), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
