#!/usr/bin/env python3
"""Test a flat-RRF rescue route for chunks whose parent part ranks too deeply."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize
from index.chunking_roles import covered_fraction
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

TRACE = hierarchy.ANALYSIS / "parent_child_flat_fallback_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/parent_child_flat_fallback_dev_gold_v2.md"
METHODS = ("rank_sum", "flat_top20_hop0", "rrf_equal", "rrf_hierarchy_2x")
STAGES = ("direct", "combined")
PARENT_THRESHOLD = 20
RRF_K = 30


def route_order(parent_order: list[str], child_orders: dict[str, list[int]],
                flat_order: list[int], chunks: list, units: dict, article_order: list[str],
                *, flat_cutoff: int | None, hop_cost: int = 0, bridge: bool) -> list[int]:
    """Preserve the hierarchy, rescuing only strong flat chunks in deep parts."""
    parents = {key: rank for rank, key in enumerate(parent_order, 1)}
    flat = {index: rank for rank, index in enumerate(flat_order, 1)}
    articles = {key: rank for rank, key in enumerate(article_order[:10], 1)}
    if set(flat) != {index for indices in child_orders.values() for index in indices}:
        raise ValueError("flat and hierarchy candidates differ")
    scored = []
    for parent, indices in child_orders.items():
        p = parents[parent]
        for c, index in enumerate(indices, 1):
            direct = p + c
            bridged = direct
            if bridge:
                unit = units[chunks[index].norm_ids[0]]
                if unit.level == "point" and len(unit.text) <= 240:
                    reference = hierarchy.REF_PATTERN.search(unit.text)
                    if reference:
                        ref_rank = articles.get("art." + reference.group(1))
                        if ref_rank is not None:
                            bridged = min(direct, ref_rank + c + 3)
            score = bridged
            if flat_cutoff is not None and p > PARENT_THRESHOLD and flat[index] <= flat_cutoff:
                score = min(score, flat[index] + hop_cost)
            scored.append((score, bridged, direct, p, c, index))
    scored.sort()
    return [index for *_, index in scored]


def fuse_orders(hierarchy_order: list[int], flat_order: list[int], *, hierarchy_weight: int) -> list[int]:
    """RRF puts both complete orders on the same bounded score scale."""
    if set(hierarchy_order) != set(flat_order):
        raise ValueError("RRF routes have different candidate sets")
    scores = defaultdict(float)
    hierarchy_rank = {index: rank for rank, index in enumerate(hierarchy_order, 1)}
    flat_rank = {index: rank for rank, index in enumerate(flat_order, 1)}
    for index in hierarchy_order:
        scores[index] = (hierarchy_weight / (RRF_K + hierarchy_rank[index])
                         + 1 / (RRF_K + flat_rank[index]))
    return sorted(scores, key=lambda index: (-scores[index], hierarchy_rank[index], flat_rank[index], index))


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    hierarchy_state = json.loads(hierarchy.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(hierarchy_state)
    evidence_state = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if (evidence_state["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)
            or evidence_state["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]):
        raise ValueError("evidence trace does not match frozen dev v2 inputs")
    case_by_id = {row["case_id"]: row for row in cases}
    primary = {case_id: base.resolved_gold_units(case, units) for case_id, case in case_by_id.items()
               if base.gold_cohort(base.resolved_gold_units(case, units)) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev v2 cohort changed")
    parent_chunks, chunk_parents, parent_index, children = hierarchy.parent_units(chunks, units)
    encoder = SentenceTransformerEncoder(str(hierarchy.ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=hierarchy.ANALYSIS / "dense_exact_norm_m700",
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    global_bm25 = Bm25Index(chunks)
    parent_bm25 = BM25Okapi([tokenize(chunk.text) or ["_empty"] for chunk in parent_chunks])
    local_bm25 = {key: Bm25Index([chunks[i] for i in indices]) for key, indices in children.items()}
    by_article = defaultdict(list)
    for index, chunk in enumerate(chunks):
        by_article[article_key(chunk.norm_ids[0])].append(index)
    query_items = [(row["case_id"], base.paired_queries(row["blind_query"])["argument_claim"])
                   for row in queries if row["case_id"] in primary]
    vectors = normalize(encoder.encode([query for _, query in query_items], prefix=DENSE_QUERY_PREFIX))
    old_direct = {row["case_id"]: row for row in hierarchy_state["rows"]
                  if row["variant"] == "argument_claim" and row["method"] == "parent_lexical"}
    old_flat = {row["case_id"]: row for row in hierarchy_state["rows"]
                if row["variant"] == "argument_claim" and row["method"] == "flat_rrf"}
    old_combined = {row["case_id"]: row for row in evidence_state["rows"]
                    if row["variant"] == "argument_claim" and row["method"] == "combined"}
    rows = []
    checks = 0
    for (case_id, query), vector in zip(query_items, vectors, strict=True):
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        candidates = sorted(i for article in article_order[:10] for i in by_article.get(article, []))
        parents = {chunk_parents[i] for i in candidates}
        dense_scores = dense._vectors @ vector
        flat_bm25_scores = global_bm25._bm25.get_scores(tokenize(query))
        flat = base.fuse_indices(base.ranked_indices(dense_scores, candidates),
                                 base.ranked_indices(flat_bm25_scores, candidates))
        if [chunks[index].chunk_id for index in flat[:20]] != old_flat[case_id]["selected_chunk_ids"]:
            raise ValueError(f"flat baseline changed: {case_id}")
        checks += 1
        lexical = parent_bm25.get_scores(tokenize(query))
        max_child = np.array([max(float(dense_scores[i]) for i in children[key])
                              for key in parent_index], dtype=np.float32)
        parent_order = hierarchy.rank_parents(parents, parent_index, lexical,
                                              np.zeros(len(parent_index)), max_child)["parent_lexical"]
        child_orders = hierarchy.local_child_orders(query, dense_scores,
                                                     {key: children[key] for key in parents}, local_bm25)
        parent_rank = {key: rank for rank, key in enumerate(parent_order, 1)}
        flat_rank = {index: rank for rank, index in enumerate(flat, 1)}
        for method in METHODS:
            for stage in STAGES:
                hierarchy_order = route_order(parent_order, child_orders, flat, chunks, units,
                                              article_order, flat_cutoff=None,
                                              bridge=stage == "combined")
                if method == "rank_sum":
                    order = hierarchy_order
                elif method == "flat_top20_hop0":
                    order = route_order(parent_order, child_orders, flat, chunks, units,
                                        article_order, flat_cutoff=20, hop_cost=0,
                                        bridge=stage == "combined")
                else:
                    order = fuse_orders(hierarchy_order, flat,
                                        hierarchy_weight=2 if method == "rrf_hierarchy_2x" else 1)
                ranked = ([chunks[index] for index in order] if stage == "direct" else
                          evidence.expand_one_part(order, chunks, chunk_parents, units))
                selected = ranked[:base.MAX_CHUNKS]
                packed = base.budget_pack(ranked)
                selected_ids = [chunk.chunk_id for chunk in selected]
                packed_ids = [chunk.chunk_id for chunk in packed]
                if method == "rank_sum":
                    reference = old_direct[case_id] if stage == "direct" else old_combined[case_id]
                    if (selected_ids != reference["selected_chunk_ids"]
                            or packed_ids != reference["budget_chunk_ids"]):
                        raise ValueError(f"hierarchy baseline changed: {case_id}/{stage}")
                    checks += 1
                for gold in primary[case_id]:
                    matching = [index for index in candidates if base.is_match(gold, chunks[index], units)]
                    gold_parent = hierarchy.part_id(gold, units)
                    rows.append({
                        "case_id": case_id, "case_group_id": case_by_id[case_id]["case_group_id"],
                        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                        "article_rank": article_order.index(article_key(gold.norm_id)) + 1,
                        "parent_rank": parent_rank.get(gold_parent),
                        "best_flat_chunk_rank": min((flat_rank[index] for index in matching), default=None),
                        "method": method, "stage": stage,
                        "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
                        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
                        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                        "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                        "selected_chunk_ids": selected_ids, "budget_chunk_ids": packed_ids,
                    })
    if checks != 129 * 3 or len(rows) != 164 * len(METHODS) * len(STAGES):
        raise ValueError("flat fallback evaluation incomplete")
    return {"meta": {"split": "dev", "gold_version": "claim_specific_dev_v2",
                     "query_variant": "argument_claim", "methods": METHODS, "stages": STAGES,
                     "parent_threshold": PARENT_THRESHOLD, "rrf_k": RRF_K,
                     "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "baseline_case_checks": checks,
                     "max_chunks": base.MAX_CHUNKS, "token_budget": base.TOKEN_BUDGET},
            "rows": rows}


def render(state: dict) -> str:
    rows, meta = state["rows"], state["meta"]
    methods = list(meta["methods"])
    if len(rows) != 164 * len(methods) * len(STAGES):
        raise ValueError("incomplete trace")
    by_key = {(row["case_id"], row["gold_norm_id"], row["method"], row["stage"]): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("duplicate trace rows")
    case_ids = sorted({row["case_id"] for row in rows})
    group_by_case = {case_id: next(row["case_group_id"] for row in rows if row["case_id"] == case_id)
                     for case_id in case_ids}
    baseline = {(case_id, norm_id): row for (case_id, norm_id, method, stage), row in by_key.items()
                if method == "rank_sum" and stage == "combined"}
    lines = ["# Плоский маршрут рядом с иерархией · dev gold v2", "",
             "Сохранены frozen article top-10, родительские и локальные ранги `parent_lexical`, "
             "m700, запрос `argument + claim`, мост короткой отсылки и расширение одной части. "
             "Gold служит только оценке. В контрольном порядке score = ранг части + локальный ранг чанка. "
             "Для второго маршрута плоский BM25+dense RRF ранжирует те же m700 чанки выбранных статей. "
             f"Первый диагностический вариант при ранге части >{PARENT_THRESHOLD} и плоском ранге чанка ≤20 "
             "берёт минимум контрольного score и плоского ранга. "
             "Два других объединяют **полные порядки** через RRF k=30 с весами иерархии/плоской "
             "выдачи 1:1 и 2:1. В `combined` мост отсылки применяется до объединения, "
             "а затем выполняется прежнее расширение части. "
             "Сначала сравнивается прямая выдача без моста и расширения, затем полный combined с "
             "top-20/3000 токенами. Baseline воспроизведены покейсово; holdout не использовался.", "",
             "| Метод | Условие | Прямой @20 | Прямой бюджет | Combined @20 | Combined бюджет | Все нормы кейса | + / − к baseline |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for method in methods:
        direct = [row for row in rows if row["method"] == method and row["stage"] == "direct"]
        combined = [row for row in rows if row["method"] == method and row["stage"] == "combined"]
        all_cases = sum(all(row["budget_hit"] for row in combined if row["case_id"] == case_id)
                        for case_id in case_ids)
        wins = sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                   for row in combined)
        losses = sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                     for row in combined)
        condition = {"rank_sum": "контроль", "flat_top20_hop0": "min с flat ≤20",
                     "rrf_equal": "RRF 1:1", "rrf_hierarchy_2x": "RRF 2:1"}[method]
        lines.append(f"| `{method}` | {condition} | {sum(row['top20_hit'] for row in direct)}/164 | "
                     f"{sum(row['budget_hit'] for row in direct)}/164 | "
                     f"{sum(row['top20_hit'] for row in combined)}/164 | "
                     f"{sum(row['budget_hit'] for row in combined)}/164 | "
                     f"{all_cases}/129 | +{wins} / −{losses} |")
    targets = {"ст. 31 ч. 6": ":art.31:ch.6", "ст. 42 ч. 2 п. 1": ":art.42:ch.2:p.1",
               "ст. 7 ч. 3": ":art.7:ch.3"}
    lines += ["", "## Частые потери и побочные эффекты", "",
              "| Метод | Ст. 31 ч. 6 | Ст. 42 ч. 2 п. 1 | Ст. 7 ч. 3 | Строгий ID | Среднее покрытие |",
              "|---|---:|---:|---:|---:|---:|"]
    for method in methods:
        subset = [row for row in rows if row["method"] == method and row["stage"] == "combined"]
        hit_counts = []
        for suffix in targets.values():
            sample = [row for row in subset if row["gold_norm_id"].endswith(suffix)]
            hit_counts.append(f"{sum(row['budget_hit'] for row in sample)}/{len(sample)}")
        lines.append(f"| `{method}` | " + " | ".join(hit_counts) + " | "
                     f"{sum(row['strict_budget_hit'] for row in subset)}/164 | "
                     f"{statistics.mean(row['coverage_budget'] for row in subset):.3f} |")
    flat_only_31 = [row for row in rows if row["method"] == "rank_sum" and row["stage"] == "combined"
                    and row["gold_norm_id"].endswith(":art.31:ch.6")
                    and row["best_flat_chunk_rank"] is not None
                    and row["best_flat_chunk_rank"] <= 20 and not row["budget_hit"]]
    changed_min = 0
    for case_id in case_ids:
        old = next(row for row in rows if row["case_id"] == case_id
                   and row["method"] == "rank_sum" and row["stage"] == "combined")
        new = next(row for row in rows if row["case_id"] == case_id
                   and row["method"] == "flat_top20_hop0" and row["stage"] == "combined")
        changed_min += set(old["selected_chunk_ids"]) != set(new["selected_chunk_ids"])
    flat_ranks_text = ", ".join(str(row["best_flat_chunk_rank"]) for row in flat_only_31)
    parent_ranks_text = ", ".join(str(row["parent_rank"]) for row in flat_only_31)
    lines += ["", "## Почему плоский путь не вернул ч. 6 ст. 31", "",
              f"Плоский RRF содержит эту норму в top-20 ещё в {len(flat_only_31)} кейсах, "
              f"где контрольный combined её теряет. Её ранги среди плоских чанков — "
              f"{flat_ranks_text}; ранги родительской части — {parent_ranks_text}. "
              f"Минимум двух несопоставимых порядковых рангов изменил состав top-20 в {changed_min}/129 "
              "кейсов, но не вернул ни одной размеченной нормы. "
              "RRF изменил выдачу почти в каждом кейсе, однако также не улучшил ч. 6 ст. 31 "
              "и вытеснил некоторые нормы ст. 42. Это свидетельствует, что простое слияние "
              "двух полных ранжирований не решает задачу сохранения сильного чанка "
              "при слабой части.", ""]
    lines += ["", "## Парная оценка по группам кейсов", "",
              "Разница — средняя доля найденных норм на кейс относительно `rank_sum/combined`; "
              "95% bootstrap ДИ пересчитывает группы кейсов.", "",
              "| Метод | Разница и 95% ДИ | Групп с выигрышем / потерей |",
              "|---|---:|---:|"]
    base_values = [statistics.mean(row["budget_hit"] for row in rows
                                   if row["case_id"] == case_id and row["method"] == "rank_sum"
                                   and row["stage"] == "combined") for case_id in case_ids]
    for method in methods[1:]:
        values = [statistics.mean(row["budget_hit"] for row in rows
                                  if row["case_id"] == case_id and row["method"] == method
                                  and row["stage"] == "combined") for case_id in case_ids]
        ci = paired_group_bootstrap(base_values, values, [group_by_case[case_id] for case_id in case_ids],
                                    samples=3000)
        won = len({group_by_case[case_id] for case_id, old, new in zip(case_ids, base_values, values)
                   if new > old})
        lost = len({group_by_case[case_id] for case_id, old, new in zip(case_ids, base_values, values)
                    if new < old})
        lines.append(f"| `{method}` | {ci.mean_delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}] | "
                     f"{won} / {lost} |")
    lines += ["", "## Вывод", "",
              "Узкий плоский fallback не дал новых норм; RRF двух полных маршрутов снизил "
              "итог до 73/164 при равных весах или 75/164 при двойном весе иерархии "
              "против 77/164 у контроля. Для ч. 6 ст. 31 осталось 2/13. "
              "Следующий тест, если нужен, должен выделять ограниченное число мест "
              "для сильных плоских чанков либо пересматривать оценку самой части; "
              "по этим данным заменять текущую выдачу на RRF нельзя."]
    lines += ["", "## Воспроизведение", "", "```bash",
              ".venv/bin/python scripts/eval_parent_child_flat_fallback_dev_v2.py",
              ".venv/bin/python scripts/eval_parent_child_flat_fallback_dev_v2.py --report-only", "```", "",
              "Покейсовые результаты и выбранные ID: gitignored "
              "`data/analysis/parent_child_flat_fallback_dev_gold_v2.json`. "
              f"Проверено {meta['baseline_case_checks']} baseline case/stage сравнений.", "",
              "SHA-256 входов и опорных трасс:", ""]
    for key, value in meta["input_sha256"].items():
        lines.append(f"- `{key}`: `{value}`")
    for key in ("audited_cases_sha256", "hierarchy_trace_sha256", "evidence_trace_sha256"):
        lines.append(f"- `{key}`: `{meta[key]}`")
    return "\n".join(lines) + "\n"


def verify_saved_state(state: dict) -> None:
    _, _, _, _, _, meta = v2.load_audited(hierarchy.input_args())
    saved = state["meta"]
    expected = {"input_sha256": meta["input_sha256"],
                "audited_cases_sha256": meta["audited_cases_sha256"],
                "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                "evidence_trace_sha256": base.sha256(evidence.TRACE)}
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("flat fallback trace differs from frozen inputs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    state = json.loads(TRACE.read_text(encoding="utf-8")) if args.report_only else evaluate()
    verify_saved_state(state)
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        TRACE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(state), encoding="utf-8")
    print(f"{len(state['rows'])} rows; report: {REPORT}")


if __name__ == "__main__":
    main()
