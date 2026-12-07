#!/usr/bin/env python3
"""Ablate argument/claim query views in frozen dev article -> part -> chunk retrieval.

Only the query used to rank parts and their local children changes. Article
top-10, m700 chunks, parent/child formulas, bridge, expansion and packing stay
fixed. Gold labels are read after ranking, for measurement only.
"""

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

from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.chunking_roles import covered_fraction  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, corpus_fingerprint, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from scripts import eval_exact_norm_funnel as base  # noqa: E402
from scripts import eval_exact_norm_funnel_dev_v2 as v2  # noqa: E402
from scripts import eval_parent_child_evidence_dev_v2 as evidence  # noqa: E402
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy  # noqa: E402
from scripts.eval_hierarchical_chunks_dev import part_id  # noqa: E402

TRACE = hierarchy.ANALYSIS / "parent_child_query_views_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/parent_child_query_views_dev_gold_v2.md"
VIEWS = ("argument", "claim", "argument_claim")
METHODS = (
    "baseline",
    "claim_only",
    "combined_parent_claim_child",
    "argument_parent_claim_child",
    "fuse_parent_3",
    "fuse_child_3",
    "fuse_both_3",
)
STAGES = ("direct", "combined")
TARGETS = {
    "ст. 31 ч. 6": ":art.31:ch.6",
    "ст. 7 ч. 3": ":art.7:ch.3",
    "ст. 42 ч. 2 п. 1": ":art.42:ch.2:p.1",
}


def query_views(blind_query: str) -> dict[str, str]:
    paired = base.paired_queries(blind_query)
    _, claim = blind_query.split(base.QUERY_SEPARATOR)
    return {"argument": paired["argument"],
            "claim": "Оспариваемое условие: " + claim,
            "argument_claim": paired["argument_claim"]}


def fused_children(views: dict[str, dict[str, list[int]]], names: tuple[str, ...],
                   candidate_parents: set[str]) -> dict[str, list[int]]:
    return {parent: hierarchy.fuse_orders([views[name][parent] for name in names])
            for parent in candidate_parents}


def orders_for_method(method: str, parent_orders: dict[str, list[str]],
                      child_orders: dict[str, dict[str, list[int]]],
                      candidate_parents: set[str]) -> tuple[list[str], dict[str, list[int]]]:
    fused_parent = hierarchy.fuse_orders([parent_orders[name] for name in VIEWS])
    fused_child = fused_children(child_orders, VIEWS, candidate_parents)
    mapping = {
        "baseline": (parent_orders["argument_claim"], child_orders["argument_claim"]),
        "claim_only": (parent_orders["claim"], child_orders["claim"]),
        "combined_parent_claim_child": (parent_orders["argument_claim"], child_orders["claim"]),
        "argument_parent_claim_child": (parent_orders["argument"], child_orders["claim"]),
        "fuse_parent_3": (fused_parent, child_orders["argument_claim"]),
        "fuse_child_3": (parent_orders["argument_claim"], fused_child),
        "fuse_both_3": (fused_parent, fused_child),
    }
    return mapping[method]


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    case_by_id = {row["case_id"]: row for row in cases}
    primary = {case_id: gold for case_id, case in case_by_id.items()
               if base.gold_cohort(gold := base.resolved_gold_units(case, units)) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev v2 cohort changed")
    parent_chunks, chunk_parents, parent_index, children = hierarchy.parent_units(chunks, units)
    encoder = SentenceTransformerEncoder(str(hierarchy.ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=hierarchy.ANALYSIS / "dense_exact_norm_m700",
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    parent_bm25 = BM25Okapi([tokenize(chunk.text) or ["_empty"] for chunk in parent_chunks])
    local_bm25 = {key: Bm25Index([chunks[i] for i in indices]) for key, indices in children.items()}
    by_article = defaultdict(list)
    for index, chunk in enumerate(chunks):
        by_article[article_key(chunk.norm_ids[0])].append(index)
    query_items = [(row["case_id"], view, query_views(row["blind_query"])[view])
                   for row in queries if row["case_id"] in primary for view in VIEWS]
    if len(query_items) != 129 * len(VIEWS) or len({case_id for case_id, _, _ in query_items}) != 129:
        raise ValueError("query cohort changed")
    query_vectors = normalize(encoder.encode([query for _, _, query in query_items], prefix=DENSE_QUERY_PREFIX))
    vectors = {(case_id, view): vector for (case_id, view, _), vector in zip(query_items, query_vectors, strict=True)}
    texts = {(case_id, view): query for case_id, view, query in query_items}
    hierarchy_state = json.loads(hierarchy.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(hierarchy_state)
    evidence_state = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if (evidence_state["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)
            or evidence_state["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]):
        raise ValueError("evidence trace does not match frozen inputs")
    old_direct = {row["case_id"]: row for row in hierarchy_state["rows"]
                  if row["variant"] == "argument_claim" and row["method"] == "parent_lexical"}
    old_combined = {row["case_id"]: row for row in evidence_state["rows"]
                    if row["variant"] == "argument_claim" and row["method"] == "combined"}
    old_combined_gold = {(row["case_id"], row["gold_norm_id"]): row for row in evidence_state["rows"]
                         if row["variant"] == "argument_claim" and row["method"] == "combined"}
    rows = []
    baseline_checks = 0
    for case_id in sorted(primary):
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        candidate_indices = sorted(i for article in article_order[:10] for i in by_article.get(article, []))
        candidate_parents = {chunk_parents[i] for i in candidate_indices}
        candidate_children = {key: children[key] for key in candidate_parents}
        parent_orders = {}
        child_orders = {}
        for view in VIEWS:
            query = texts[case_id, view]
            vector = vectors[case_id, view]
            dense_scores = dense._vectors @ vector
            lexical = parent_bm25.get_scores(tokenize(query))
            max_child = np.array([max(float(dense_scores[i]) for i in children[key])
                                  for key in parent_index], dtype=np.float32)
            parent_orders[view] = hierarchy.rank_parents(
                candidate_parents, parent_index, lexical,
                np.zeros(len(parent_index)), max_child)["parent_lexical"]
            child_orders[view] = hierarchy.local_child_orders(query, dense_scores, candidate_children, local_bm25)
        for method in METHODS:
            parent_order, local_orders = orders_for_method(method, parent_orders, child_orders, candidate_parents)
            direct = hierarchy.traverse_children(parent_order, local_orders)
            bridged = evidence.reference_bridge(direct, parent_order, local_orders, chunks, units, article_order)
            rankings = {
                "direct": [chunks[index] for index in direct],
                "combined": evidence.expand_one_part(bridged, chunks, chunk_parents, units),
            }
            for stage in STAGES:
                ranked = rankings[stage]
                selected = ranked[:base.MAX_CHUNKS]
                packed = base.budget_pack(ranked)
                selected_ids = [chunk.chunk_id for chunk in selected]
                packed_ids = [chunk.chunk_id for chunk in packed]
                if method == "baseline":
                    reference = (old_direct if stage == "direct" else old_combined)[case_id]
                    if (selected_ids != reference["selected_chunk_ids"]
                            or packed_ids != reference["budget_chunk_ids"]):
                        raise ValueError(f"baseline changed: {case_id}/{stage}")
                    baseline_checks += 1
                for gold in primary[case_id]:
                    parent = part_id(gold, units)
                    article_rank = article_order.index(article_key(gold.norm_id)) + 1
                    result = {
                        "case_id": case_id, "case_group_id": case_by_id[case_id]["case_group_id"],
                        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                        "article_rank": article_rank, "method": method, "stage": stage,
                        "parent_rank": parent_order.index(parent) + 1 if parent in candidate_parents else None,
                        "local_child_rank": next((rank for rank, i in enumerate(local_orders.get(parent, []), 1)
                                                  if base.is_match(gold, chunks[i], units)), None),
                        "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
                        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
                        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                        "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                        "selected_chunk_ids": selected_ids,
                        "budget_chunk_ids": packed_ids,
                    }
                    if method == "baseline" and stage == "combined":
                        gold_reference = old_combined_gold[case_id, gold.norm_id]
                        for field in ("budget_hit", "strict_budget_hit", "coverage_budget"):
                            if result[field] != gold_reference[field]:
                                raise ValueError(f"baseline gold metric changed: {case_id}/{gold.norm_id}/{field}")
                    rows.append(result)
    if baseline_checks != 129 * len(STAGES) or len(rows) != 164 * len(METHODS) * len(STAGES):
        raise ValueError("query-view experiment is incomplete")
    return {"meta": {"split": "dev", "gold_version": "claim_specific_dev_v2",
                     "views": VIEWS, "methods": METHODS, "stages": STAGES,
                     "claim_query_format": "Оспариваемое условие: {claim}",
                     "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "article_ranking_sha256": base.sha256(hierarchy.input_args().article_ranking),
                     "child_corpus_fingerprint": corpus_fingerprint(chunks),
                     "parent_corpus_fingerprint": corpus_fingerprint(parent_chunks),
                     "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "model": DENSE_MODEL, "query_prefix": DENSE_QUERY_PREFIX,
                     "document_prefix": "", "parent_rrf_k": 30,
                     "child_rrf_k": base.RRF_K, "query_fusion_rrf_k": 30,
                     "baseline_case_checks": baseline_checks,
                     "max_chunks": base.MAX_CHUNKS, "token_budget": base.TOKEN_BUDGET},
            "rows": rows}


def render(state: dict) -> str:
    rows = state["rows"]
    if len(rows) != 164 * len(METHODS) * len(STAGES):
        raise ValueError("incomplete query-view trace")
    lookup = {(row["case_id"], row["gold_norm_id"], row["stage"], row["method"]): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate trace rows")
    case_ids = sorted({row["case_id"] for row in rows})
    groups = {case_id: next(row["case_group_id"] for row in rows if row["case_id"] == case_id)
              for case_id in case_ids}
    base_combined = {(row["case_id"], row["gold_norm_id"]): row for row in rows
                     if row["method"] == "baseline" and row["stage"] == "combined"}
    labels = {
        "baseline": "Оба уровня: довод + условие",
        "claim_only": "Оба уровня: только условие",
        "combined_parent_claim_child": "Часть: оба; ребёнок: условие",
        "argument_parent_claim_child": "Часть: довод; ребёнок: условие",
        "fuse_parent_3": "Часть: RRF 3 видов; ребёнок: оба",
        "fuse_child_3": "Часть: оба; ребёнок: RRF 3 видов",
        "fuse_both_3": "Оба уровня: RRF 3 видов",
    }
    lines = ["# Отдельные виды запроса для части и чанка · dev gold v2", "",
             "Сравнение на 129 кейсах и 164 точных gold-нормах. Выдача статей top-10 фиксирована. "
             "Сохранены m700, индексы, формулы BM25+dense RRF для детей и BM25 полного текста "
             "части + max dense ребёнка для частей, мост отсылок, расширение одной части и "
             "бюджет 20 чанков / 3000 оценочных токенов. Меняется только вид запроса, "
             "используемый при ранжировании части и ребёнка. Gold не участвует в поиске; "
             "holdout и рабочий pipeline не использовались.", "",
             "`Довод` — исходная усечённая часть `blind_query` до разделителя. `Условие` — "
             "точный текст после разделителя с меткой `Оспариваемое условие:`. `Оба` — "
             "исходный `blind_query`. RRF трёх видов с равными весами, `k=30`; "
             "для детей ранг объединяется отдельно в каждой части. Baseline воспроизведён "
             f"по ID выбранных и упакованных чанков для {state['meta']['baseline_case_checks']} "
             "пар кейс × стадия. Для 129 запросов основной когорты ни один вид не превысил "
             "лимит dense 512 токенов: максимумы составили 308 (довод), 286 (условие), "
             "471 (оба); медианы 229, 40 и 270 соответственно.", "",
             "| Метод | Запросы для частей и детей | Direct @20 | Direct бюджет | Combined @20 | Combined бюджет | Все нормы кейса | Строгий ID | Покрытие | + / − к baseline |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        direct = [row for row in rows if row["method"] == method and row["stage"] == "direct"]
        combined = [row for row in rows if row["method"] == method and row["stage"] == "combined"]
        all_cases = sum(all(row["budget_hit"] for row in combined if row["case_id"] == case_id)
                        for case_id in case_ids)
        wins = sum(row["budget_hit"] and not base_combined[row["case_id"], row["gold_norm_id"]]["budget_hit"]
                   for row in combined)
        losses = sum(not row["budget_hit"] and base_combined[row["case_id"], row["gold_norm_id"]]["budget_hit"]
                     for row in combined)
        lines.append(f"| `{method}` | {labels[method]} | {sum(row['top20_hit'] for row in direct)}/164 | "
                     f"{sum(row['budget_hit'] for row in direct)}/164 | "
                     f"{sum(row['top20_hit'] for row in combined)}/164 | "
                     f"{sum(row['budget_hit'] for row in combined)}/164 | {all_cases}/129 | "
                     f"{sum(row['strict_budget_hit'] for row in combined)}/164 | "
                     f"{statistics.mean(row['coverage_budget'] for row in combined):.3f} | +{wins} / −{losses} |")
    lines += ["", "## Частые потери", "",
              "Попадание — после `combined` и бюджета. Медианный ранг части считается лишь там, "
              "где gold-статья есть в frozen top-10.", "",
              "| Gold-норма | Меток | Статья @10 | " + " | ".join(f"{method}: бюджет / медиана части" for method in METHODS) + " |",
              "|---|---:|---:|" + "---:|" * len(METHODS)]
    for label, suffix in TARGETS.items():
        baseline = [row for row in rows if row["method"] == "baseline" and row["stage"] == "combined"
                    and row["gold_norm_id"].endswith(suffix)]
        cells = []
        for method in METHODS:
            sample = [row for row in rows if row["method"] == method and row["stage"] == "combined"
                      and row["gold_norm_id"].endswith(suffix)]
            ranks = [row["parent_rank"] for row in sample if row["parent_rank"] is not None]
            median = f"{statistics.median(ranks):g}" if ranks else "—"
            cells.append(f"{sum(row['budget_hit'] for row in sample)}/{len(sample)} / {median}")
        lines.append(f"| {label} | {len(baseline)} | {sum(row['article_rank'] <= 10 for row in baseline)}/{len(baseline)} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Парная оценка по группам кейсов", "",
              "Разница — средняя доля найденных норм на кейс относительно baseline. "
              "95% bootstrap ДИ пересчитывает группы, а не повторяющиеся метки; 10 000 повторов.", "",
              "| Метод | Разница и 95% ДИ | Групп с выигрышем / потерей |",
              "|---|---:|---:|"]
    base_values = [statistics.mean(row["budget_hit"] for row in rows
                                   if row["case_id"] == case_id and row["method"] == "baseline"
                                   and row["stage"] == "combined") for case_id in case_ids]
    for method in METHODS[1:]:
        values = [statistics.mean(row["budget_hit"] for row in rows
                                  if row["case_id"] == case_id and row["method"] == method
                                  and row["stage"] == "combined") for case_id in case_ids]
        ci = paired_group_bootstrap(base_values, values, [groups[case_id] for case_id in case_ids])
        wins = len({groups[case_id] for case_id, old, new in zip(case_ids, base_values, values, strict=True)
                    if new > old})
        losses = len({groups[case_id] for case_id, old, new in zip(case_ids, base_values, values, strict=True)
                      if new < old})
        lines.append(f"| `{method}` | {ci.mean_delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}] | "
                     f"{wins} / {losses} |")
    lines += ["", "## Изменившиеся нормы", "",
              "Показаны только нормы с изменением попадания в диагностический бюджет; "
              "частоты относятся к кейсам, не к уникальным юридическим нормам.", "",
              "| Метод | Норма | Новых попаданий | Потерь | Групп с изменением |",
              "|---|---|---:|---:|---:|"]
    for method in METHODS[1:]:
        changed = defaultdict(lambda: {"wins": 0, "losses": 0, "groups": set()})
        for row in rows:
            if row["method"] != method or row["stage"] != "combined":
                continue
            old = base_combined[row["case_id"], row["gold_norm_id"]]
            if row["budget_hit"] == old["budget_hit"]:
                continue
            item = changed[row["gold_norm_id"]]
            item["wins" if row["budget_hit"] else "losses"] += 1
            item["groups"].add(row["case_group_id"])
        for norm_id, item in sorted(changed.items(), key=lambda pair: (-(pair[1]["wins"] + pair[1]["losses"]), pair[0])):
            lines.append(f"| `{method}` | `{norm_id}` | {item['wins']} | {item['losses']} | {len(item['groups'])} |")
        if not changed:
            lines.append(f"| `{method}` | — | 0 | 0 | 0 |")
    lines += ["", "## Вывод", "",
              "Разделение запроса не улучшило итоговое попадание при прежнем бюджете. "
              "Только условие поднимает п. 1 ч. 2 ст. 42 с 10 до 12/32, но общий результат "
              "падает с 77 до 58/164: десять новых попаданий сопровождаются 29 потерями, "
              "прежде всего по ст. 33 ч. 1 п. 1 и ст. 42 ч. 1 п. 12. Раздельные запросы "
              "к части и ребёнку дали 72 и 71/164, также ниже baseline. RRF трёх видов "
              "для детей повысил попадание в top-20 с 84 до 86/164, но "
              "после упаковки снизил его с 77 до 75/164: две ранее найденные нормы "
              "остались в top-20, однако не уместились в 3000 токенов. Это указывает "
              "на чувствительность упаковки к порядку, а не на выигрыш поиска. "
              "Групповые интервалы не поддерживают замену текущего запроса этими вариантами. "
              "У ст. 31 ч. 6 остаётся 2/13 при лучшем близком варианте; у ст. 7 ч. 3 — 0/9, "
              "включая пять кейсов, где уже потеряна статья.", "",
              "Тест не исключает другие способы выделения условия, но дополнительные веса "
              "и пороги на том же dev сейчас дали бы риск подгонки. Из этого опыта не следует "
              "изменять рабочий retrieval.", "",
              ]
    lines += ["", "## Воспроизведение", "", "```bash",
              ".venv/bin/python scripts/eval_parent_child_query_views_dev_v2.py",
              ".venv/bin/python scripts/eval_parent_child_query_views_dev_v2.py --report-only",
              "```", "",
              "Покейсовые ранги и выбранные ID: gitignored "
              "`data/analysis/parent_child_query_views_dev_gold_v2.json`.", "",
              "Зафиксированные входы и контрольные трассы:", ""]
    for key, value in state["meta"]["input_sha256"].items():
        lines.append(f"- `{key}`: `{value}`")
    for key in ("audited_cases_sha256", "article_ranking_sha256", "child_corpus_fingerprint",
                "parent_corpus_fingerprint", "hierarchy_trace_sha256", "evidence_trace_sha256"):
        lines.append(f"- `{key}`: `{state['meta'][key]}`")
    lines.append("")
    return "\n".join(lines)


def verify_saved_state(state: dict) -> None:
    _, _, _, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    parent_chunks, _, _, _ = hierarchy.parent_units(chunks, units)
    expected = {"input_sha256": meta["input_sha256"],
                "audited_cases_sha256": meta["audited_cases_sha256"],
                "article_ranking_sha256": base.sha256(hierarchy.input_args().article_ranking),
                "child_corpus_fingerprint": corpus_fingerprint(chunks),
                "parent_corpus_fingerprint": corpus_fingerprint(parent_chunks),
                "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                "evidence_trace_sha256": base.sha256(evidence.TRACE)}
    if any(state["meta"].get(key) != value for key, value in expected.items()):
        raise ValueError("query-view trace differs from frozen inputs")
    reference = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    reference_by_gold = {(row["case_id"], row["gold_norm_id"]): row for row in reference["rows"]
                         if row["variant"] == "argument_claim" and row["method"] == "combined"}
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in state["rows"]
                if row["method"] == "baseline" and row["stage"] == "combined"}
    if len(reference_by_gold) != 164 or set(baseline) != set(reference_by_gold):
        raise ValueError("baseline gold labels do not match evidence trace")
    for key, row in baseline.items():
        frozen = reference_by_gold[key]
        for field in ("selected_chunk_ids", "budget_chunk_ids", "budget_hit",
                      "strict_budget_hit", "coverage_budget"):
            if row[field] != frozen[field]:
                raise ValueError(f"baseline differs from evidence trace: {key}/{field}")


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
