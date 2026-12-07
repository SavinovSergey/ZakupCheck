#!/usr/bin/env python3
"""Dev-only ablation: replace one long retrieved part with its exact short points.

The article and chunk rankings are frozen. Gold labels are read only after
evidence selection. Point candidates come from the same source law edition.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize
from index.chunking_roles import covered_fraction
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from schemas.corpus import Chunk
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy
from scripts import eval_parent_child_late_evidence_dev_v2 as late

TRACE = hierarchy.ANALYSIS / "compact_point_evidence_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/compact_point_evidence_dev_gold_v2.md"
METHODS = ("combined", "compact_1", "compact_2", "compact_3", "compact_all")
MAX_POINT_CHARS = 700


def point_candidates(parent: str, units: dict, chunks: list[Chunk]) -> list[tuple[Chunk, list[int]]]:
    part = units[parent]
    result = []
    for unit in sorted(units.values(), key=lambda item: item.order):
        if (unit.parent_norm_id != parent or unit.level != "point" or unit.is_repealed
                or not unit.text.strip() or len(unit.text) > MAX_POINT_CHARS):
            continue
        if not (part.char_start <= unit.char_start < unit.char_end <= part.char_end
                and unit.text in part.text):
            raise ValueError(f"point is not a verbatim source span: {unit.norm_id}")
        related = [i for i, chunk in enumerate(chunks) if unit.norm_id in chunk.norm_ids]
        if not related:
            raise ValueError(f"point has no source m700 chunk: {unit.norm_id}")
        result.append((Chunk(chunk_id="exact_point:" + unit.norm_id,
                             edition_id=unit.edition_id, chunking="point", text=unit.text,
                             char_start=unit.char_start, char_end=unit.char_end,
                             norm_ids=[unit.norm_id]), related))
    return result


def rank_points(query: str, vector: np.ndarray, candidates: list[tuple[Chunk, list[int]]],
                dense_vectors: np.ndarray) -> list[Chunk]:
    points = [chunk for chunk, _ in candidates]
    if not points:
        return []
    lexical = Bm25Index(points)._bm25.get_scores(tokenize(query))
    dense = [max(float(dense_vectors[i] @ vector) for i in indices) for _, indices in candidates]
    lex_order = base.ranked_indices(lexical, list(range(len(points))))
    dense_order = base.ranked_indices(np.asarray(dense), list(range(len(points))))
    return [points[i] for i in base.fuse_indices(dense_order, lex_order)]


def compact(selected: list[Chunk], points: list[Chunk], count: int) -> list[Chunk]:
    if not points:
        return selected
    if count < 1:
        raise ValueError("count must be positive")
    full_positions = [i for i, chunk in enumerate(selected)
                      if chunk.chunk_id.startswith("full_part:")]
    if len(full_positions) > 1:
        raise ValueError("frozen expansion contains more than one full part")
    if not full_positions or not points:
        return selected
    index = full_positions[0]
    return (selected[:index] + points[:count] + selected[index + 1:])[:base.MAX_CHUNKS]


def label(case: dict, gold, method: str, selected: list[Chunk], packed: list[Chunk],
          units: dict, article_rank: int) -> dict:
    return {
        "case_id": case["case_id"], "case_group_id": case["case_group_id"],
        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
        "article_rank": article_rank, "method": method,
        "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
        "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
        "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
        "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
        "packed_cost": sum(map(late.cost, packed)),
    }


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    previous = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(json.loads(hierarchy.TRACE.read_text(encoding="utf-8")))
    if (previous["meta"]["input_sha256"] != meta["input_sha256"]
            or previous["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]
            or previous["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)):
        raise ValueError("frozen evidence trace differs")
    by_case = {case["case_id"]: case for case in cases}
    primary = {case_id: gold for case_id, case in by_case.items()
               if base.gold_cohort(gold := base.resolved_gold_units(case, units)) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev cohort changed")
    frozen = {(row["case_id"], row["gold_norm_id"]): row for row in previous["rows"]
              if row["variant"] == "argument_claim" and row["method"] == "combined"}
    by_chunk_id = {chunk.chunk_id: chunk for chunk in chunks}
    if len(by_chunk_id) != len(chunks):
        raise ValueError("duplicate chunk ID")
    all_full = {chunk_id.removeprefix("full_part:")
                for row in frozen.values() for chunk_id in row["selected_chunk_ids"]
                if chunk_id.startswith("full_part:")}
    candidates = {parent: point_candidates(parent, units, chunks) for parent in all_full}
    encoder = SentenceTransformerEncoder(str(hierarchy.ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    dense_index = DenseIndex.load_cached(chunks, encoder,
                                         cache_dir=hierarchy.ANALYSIS / "dense_exact_norm_m700",
                                         model_name=DENSE_MODEL, max_chunk=700)
    if dense_index is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    query_by_id = {row["case_id"]: base.paired_queries(row["blind_query"])["argument_claim"]
                   for row in queries if row["case_id"] in primary}
    if set(query_by_id) != set(primary):
        raise ValueError("case/query ID mismatch")
    case_ids = sorted(primary)
    vectors = normalize(encoder.encode([query_by_id[case_id] for case_id in case_ids],
                                       prefix=DENSE_QUERY_PREFIX))
    rows = []
    pack_rows = []
    for case_id, vector in zip(case_ids, vectors, strict=True):
        golds = primary[case_id]
        reference = frozen[case_id, golds[0].norm_id]
        selected = [late.source_chunk(chunk_id, by_chunk_id, units)
                    for chunk_id in reference["selected_chunk_ids"]]
        baseline_packed = base.budget_pack(selected)
        if [chunk.chunk_id for chunk in baseline_packed] != reference["budget_chunk_ids"]:
            raise ValueError(f"baseline budget differs: {case_id}")
        full = next((chunk for chunk in selected if chunk.chunk_id.startswith("full_part:")), None)
        parent = full.chunk_id.removeprefix("full_part:") if full else None
        ordered_points = (rank_points(query_by_id[case_id], vector, candidates[parent],
                                      dense_index._vectors) if parent else [])
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        for method in METHODS:
            count = len(ordered_points) if method == "compact_all" else (
                0 if method == "combined" else int(method[-1]))
            candidate = selected if method == "combined" else compact(selected, ordered_points, count)
            packed = base.budget_pack(candidate)
            if len(candidate) > 20 or len(packed) > 20 or sum(map(late.cost, packed)) > 3000:
                raise ValueError(f"budget exceeded: {case_id}/{method}")
            pack_rows.append({"case_id": case_id, "method": method, "full_parent": parent,
                              "point_order": [chunk.chunk_id for chunk in ordered_points],
                              "selected_chunk_ids": [chunk.chunk_id for chunk in candidate],
                              "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
                              "packed_cost": sum(map(late.cost, packed))})
            for gold in golds:
                row = label(by_case[case_id], gold, method, candidate, packed, units,
                            article_order.index(base.article_key(gold.norm_id)) + 1)
                if method == "combined":
                    old = frozen[case_id, gold.norm_id]
                    for field in ("top20_hit", "budget_hit", "strict_budget_hit",
                                  "coverage_budget", "selected_chunk_ids", "budget_chunk_ids"):
                        if row[field] != old[field]:
                            raise ValueError(f"baseline differs: {case_id}/{gold.norm_id}/{field}")
                rows.append(row)
    if len(rows) != 164 * len(METHODS) or len(pack_rows) != 129 * len(METHODS):
        raise ValueError("incomplete evaluation")
    return {"meta": {"split": "dev", "gold_version": "claim_specific_dev_v2",
                     "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "article_ranking_sha256": base.sha256(hierarchy.input_args().article_ranking),
                     "max_point_chars": MAX_POINT_CHARS, "methods": list(METHODS),
                     "query_variant": "argument_claim", "max_chunks": 20,
                     "token_budget": 3000, "token_estimator": "ceil(characters/3)"},
            "packs": pack_rows, "rows": rows}


def report(state: dict) -> str:
    by_method = {method: [row for row in state["rows"] if row["method"] == method]
                 for method in METHODS}
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in by_method["combined"]}
    lines = ["# Компактные точные пункты вместо полной части · dev gold v2", "",
             "Frozen top-10 статей и иерархический порядок evidence не пересчитывались. "
             "Если в top-20 есть одна расширенная полная часть, она заменяется на один, "
             "два, три или все доступные короткие пункты (не более 700 символов каждый) "
             "из той же части. "
             "Пункты ранжируются локальным BM25+dense RRF; dense пункта — максимум его "
             "исходных m700 чанков. Текст каждого пункта дословно содержится в тексте "
             "родительской части корпуса. "
             "Gold не участвует в отборе. Диагностический бюджет: 20 элементов / 3000 токенов. "
             "Генератор, holdout и рабочий pipeline не затрагивались.", "",
             "| Метод | Норм @20 | Норм в бюджете | Все нормы кейса | Строгий ID | Среднее покрытие | + / − к базе |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        sample = by_method[method]
        summary = hierarchy.summary(sample)
        lookup = {(row["case_id"], row["gold_norm_id"]): row for row in sample}
        gains = sum(not old["budget_hit"] and lookup[key]["budget_hit"] for key, old in baseline.items())
        losses = sum(old["budget_hit"] and not lookup[key]["budget_hit"] for key, old in baseline.items())
        lines.append(f"| `{method}` | {summary['top20']}/164 | {summary['budget']}/164 | "
                     f"{summary['all_cases']}/129 | {summary['strict']}/164 | "
                     f"{summary['mean_coverage']:.3f} | +{gains} / −{losses} |")
    lines.extend(["", "## Изменения по нормам", "",
                  "| Метод | Норма | Новых | Потерь |", "|---|---|---:|---:|"])
    for method in METHODS[1:]:
        counts = defaultdict(lambda: [0, 0])
        for row in by_method[method]:
            old = baseline[row["case_id"], row["gold_norm_id"]]
            if row["budget_hit"] != old["budget_hit"]:
                counts[row["gold_norm_id"]][0 if row["budget_hit"] else 1] += 1
        for norm, (gain, loss) in sorted(counts.items(), key=lambda item: -sum(item[1])):
            lines.append(f"| `{method}` | `{norm}` | {gain} | {loss} |")
    lines.extend(["", "## Покейсовые изменения и бюджет", "",
                  "| Метод | Изменённых пакетов | Средняя стоимость | Полных частей в бюджете | Точных пунктов в бюджете |",
                  "|---|---:|---:|---:|---:|"])
    packs = {method: [row for row in state["packs"] if row["method"] == method]
             for method in METHODS}
    baseline_packs = {row["case_id"]: row for row in packs["combined"]}
    for method in METHODS:
        sample = packs[method]
        changed = sum(row["budget_chunk_ids"] != baseline_packs[row["case_id"]]["budget_chunk_ids"]
                      for row in sample)
        full = sum(any(chunk_id.startswith("full_part:") for chunk_id in row["budget_chunk_ids"])
                   for row in sample)
        exact = sum(sum(chunk_id.startswith("exact_point:") for chunk_id in row["budget_chunk_ids"])
                    for row in sample)
        lines.append(f"| `{method}` | {changed}/129 | {statistics.mean(row['packed_cost'] for row in sample):.0f} "
                     f"| {full}/129 | {exact} |")
    _, _, _, _, units, _ = base.load_inputs(hierarchy.input_args())
    source_coverage = []
    omitted = Counter()
    for row in packs["compact_all"]:
        if not row["full_parent"] or not any(
                chunk_id.startswith("exact_point:") for chunk_id in row["selected_chunk_ids"]):
            continue
        part = units[row["full_parent"]]
        point_ids = {chunk_id.removeprefix("exact_point:") for chunk_id in row["budget_chunk_ids"]
                     if chunk_id.startswith("exact_point:")}
        spans = sorted((units[norm_id].char_start, units[norm_id].char_end) for norm_id in point_ids)
        covered = 0
        cursor = part.char_start
        for start, end in spans:
            covered += max(0, min(end, part.char_end) - max(start, cursor))
            cursor = max(cursor, end)
        source_coverage.append(covered / (part.char_end - part.char_start))
        for unit in units.values():
            if unit.parent_norm_id == part.norm_id and unit.norm_id not in point_ids:
                omitted[unit.norm_id] += 1
    lines.extend(["", "## Полнота исходной части", "",
                  f"В {len(source_coverage)} top-20 пакетах полная часть заменена пунктами. "
                  f"Попавшие в бюджет короткие пункты покрывают в среднем {statistics.mean(source_coverage):.3f} "
                  f"её исходного символьного интервала (минимум {min(source_coverage):.3f}). "
                  "Это диагностическая мера полноты, а не оценка юридической достаточности. "
                  f"Длинный `art.42:ch.2:p.6` отсутствует в {omitted['44FZ:2026-08-04:art.42:ch.2:p.6']} "
                  "пакетах; текст вводной фразы части также исключён. Бинарная gold-метрика "
                  "не показывает потери неразмеченных норм.", ""])
    lines.extend(["", "## Парная оценка по группам кейсов", "",
                  "| Метод | Средняя разница доли найденных норм и 95% ДИ | Групп с выигрышем / потерей |",
                  "|---|---:|---:|"])
    case_groups = {row["case_id"]: row["case_group_id"] for row in by_method["combined"]}
    case_ids = sorted(case_groups)
    for method in METHODS[1:]:
        candidate = {(row["case_id"], row["gold_norm_id"]): row for row in by_method[method]}
        old_scores = []
        new_scores = []
        changed_groups = defaultdict(list)
        for case_id in case_ids:
            keys = [key for key in baseline if key[0] == case_id]
            old_score = statistics.mean(baseline[key]["budget_hit"] for key in keys)
            new_score = statistics.mean(candidate[key]["budget_hit"] for key in keys)
            old_scores.append(old_score)
            new_scores.append(new_score)
            changed_groups[case_groups[case_id]].append(new_score - old_score)
        interval = paired_group_bootstrap(old_scores, new_scores,
                                          [case_groups[case_id] for case_id in case_ids])
        gain = sum(any(delta > 0 for delta in values) for values in changed_groups.values())
        loss = sum(any(delta < 0 for delta in values) for values in changed_groups.values())
        lines.append(f"| `{method}` | {interval.mean_delta:+.3f} "
                     f"[{interval.low:+.3f}; {interval.high:+.3f}] | {gain} / {loss} |")
    lines.extend(["", "Покейсовые ID выбранных пунктов, ранги и покрытие: gitignored "
                  "`data/analysis/compact_point_evidence_dev_gold_v2.json`.", "",
                  "Воспроизведение:", "", "```bash",
                  ".venv/bin/python scripts/eval_compact_point_evidence_dev_v2.py",
                  ".venv/bin/python scripts/eval_compact_point_evidence_dev_v2.py --report-only",
                  "```", "", "SHA-256 входов:", ""])
    for name, value in state["meta"]["input_sha256"].items():
        lines.append(f"- `{name}`: `{value}`")
    lines.append(f"- `audited_cases`: `{state['meta']['audited_cases_sha256']}`")
    lines.append(f"- `evidence_trace`: `{state['meta']['evidence_trace_sha256']}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    report_only = "--report-only" in sys.argv[1:]
    if report_only:
        state = json.loads(TRACE.read_text(encoding="utf-8"))
    else:
        state = evaluate()
        TRACE.parent.mkdir(parents=True, exist_ok=True)
        TRACE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(state), encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
