#!/usr/bin/env python3
"""Measure top-K and diagnostic token caps with a fixed combined ranking on dev.

This changes only the diagnostic selection and packing caps. It does not
rerank articles, parts or chunks and does not change the production pipeline.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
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

TRACE = hierarchy.ANALYSIS / "hierarchy_context_caps_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/hierarchy_context_caps_dev_gold_v2.md"
TOP_K = (20, 30, 40)
TOKEN_BUDGETS = (3000, 4000, 5000)
BASELINE = (20, 3000)


def pack(ranked: list, top_k: int, token_budget: int) -> list:
    result = []
    remaining = token_budget
    for chunk in ranked[:top_k]:
        cost = max(1, math.ceil(len(chunk.text) / 3))
        if cost <= remaining:
            result.append(chunk)
            remaining -= cost
    return result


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
    query_items = [(row["case_id"], base.paired_queries(row["blind_query"])["argument_claim"])
                   for row in queries if row["case_id"] in primary]
    if len(query_items) != 129 or len({case_id for case_id, _ in query_items}) != 129:
        raise ValueError("query cohort changed")
    vectors = normalize(encoder.encode([query for _, query in query_items], prefix=DENSE_QUERY_PREFIX))
    hierarchy.verify_saved_state(json.loads(hierarchy.TRACE.read_text(encoding="utf-8")))
    frozen = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if (frozen["meta"]["input_sha256"] != meta["input_sha256"]
            or frozen["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)
            or frozen["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]):
        raise ValueError("frozen evidence trace differs from inputs")
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in frozen["rows"]
                if row["variant"] == "argument_claim" and row["method"] == "combined"}
    if len(baseline) != 164:
        raise ValueError("frozen evidence baseline is incomplete")
    rows = []
    checks = 0
    for (case_id, query), vector in zip(query_items, vectors, strict=True):
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        candidates = sorted(i for article in article_order[:10] for i in by_article.get(article, []))
        parents = {chunk_parents[i] for i in candidates}
        dense_scores = dense._vectors @ vector
        lexical = parent_bm25.get_scores(tokenize(query))
        max_child = np.array([max(float(dense_scores[i]) for i in children[key])
                              for key in parent_index], dtype=np.float32)
        parent_order = hierarchy.rank_parents(parents, parent_index, lexical,
                                              np.zeros(len(parent_index)), max_child)["parent_lexical"]
        child_orders = hierarchy.local_child_orders(
            query, dense_scores, {key: children[key] for key in parents}, local_bm25)
        direct = hierarchy.traverse_children(parent_order, child_orders)
        bridged = evidence.reference_bridge(direct, parent_order, child_orders,
                                            chunks, units, article_order)
        ranked = evidence.expand_one_part(bridged, chunks, chunk_parents, units)
        for top_k in TOP_K:
            selected = ranked[:top_k]
            selected_ids = [chunk.chunk_id for chunk in selected]
            for token_budget in TOKEN_BUDGETS:
                packed = pack(ranked, top_k, token_budget)
                packed_ids = [chunk.chunk_id for chunk in packed]
                if (top_k, token_budget) == BASELINE:
                    reference = baseline[case_id, primary[case_id][0].norm_id]
                    if (selected_ids != reference["selected_chunk_ids"]
                            or packed_ids != reference["budget_chunk_ids"]):
                        raise ValueError(f"baseline changed for {case_id}")
                    checks += 1
                for gold in primary[case_id]:
                    row = {
                        "case_id": case_id, "case_group_id": case_by_id[case_id]["case_group_id"],
                        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                        "article_rank": article_order.index(article_key(gold.norm_id)) + 1,
                        "top_k": top_k, "token_budget": token_budget,
                        "top_k_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
                        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
                        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                        "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                        "selected_chunk_ids": selected_ids,
                        "budget_chunk_ids": packed_ids,
                    }
                    if (top_k, token_budget) == BASELINE:
                        reference = baseline[case_id, gold.norm_id]
                        for field in ("top_k_hit", "budget_hit", "strict_budget_hit", "coverage_budget",
                                      "selected_chunk_ids", "budget_chunk_ids"):
                            frozen_field = "top20_hit" if field == "top_k_hit" else field
                            if row[field] != reference[frozen_field]:
                                raise ValueError(f"baseline differs: {case_id}/{gold.norm_id}/{field}")
                    rows.append(row)
    if checks != 129 or len(rows) != 164 * len(TOP_K) * len(TOKEN_BUDGETS):
        raise ValueError("cap experiment is incomplete")
    return {"meta": {"split": "dev", "gold_version": "claim_specific_dev_v2",
                     "query_variant": "argument_claim", "top_k": list(TOP_K),
                     "token_budgets": list(TOKEN_BUDGETS), "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "article_ranking_sha256": base.sha256(hierarchy.input_args().article_ranking),
                     "child_corpus_fingerprint": corpus_fingerprint(chunks),
                     "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "model": DENSE_MODEL, "baseline_case_checks": checks,
                     "token_estimator": "ceil(characters/3)"}, "rows": rows}


def render(state: dict) -> str:
    rows = state["rows"]
    if len(rows) != 164 * len(TOP_K) * len(TOKEN_BUDGETS):
        raise ValueError("incomplete cap trace")
    by_key = {(row["case_id"], row["gold_norm_id"], row["top_k"], row["token_budget"]): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("duplicate cap trace rows")
    case_ids = sorted({row["case_id"] for row in rows})
    groups = {case_id: next(row["case_group_id"] for row in rows if row["case_id"] == case_id)
              for case_id in case_ids}
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in rows
                if (row["top_k"], row["token_budget"]) == BASELINE}
    lines = ["# Диагностические лимиты контекста · dev gold v2", "",
             "Сохранены фиксированные top-10 статей и полный порядок `combined`: "
             "иерархия `parent_lexical`, мост отсылки, расширение одной части. "
             "Меняются только первые K элементов, доступные жадной упаковке, и её "
             "диагностический бюджет. Оценка токенов — `ceil(символы/3)`. "
             "Gold служит только оценке. Holdout, генератор и рабочий pipeline не затронуты. "
             f"Контроль 20/3000 совпал с прежней трассой в {state['meta']['baseline_case_checks']} кейсах.", "",
             "Основная когорта: 129 кейсов / 164 точные нормы уровня части или пункта. "
             "Рейтинг статей, ранги частей и чанков не пересчитывались между строками таблицы.", "",
             "| Top-K | Токенов | Норм @K | Норм в бюджете | Все нормы кейса | Строгий ID | Покрытие | + / − к 20/3000 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for top_k in TOP_K:
        for token_budget in TOKEN_BUDGETS:
            sample = [row for row in rows if row["top_k"] == top_k and row["token_budget"] == token_budget]
            all_cases = sum(all(row["budget_hit"] for row in sample if row["case_id"] == case_id)
                            for case_id in case_ids)
            wins = sum(row["budget_hit"] and not baseline[row["case_id"], row["gold_norm_id"]]["budget_hit"]
                       for row in sample)
            losses = sum(not row["budget_hit"] and baseline[row["case_id"], row["gold_norm_id"]]["budget_hit"]
                         for row in sample)
            lines.append(f"| {top_k} | {token_budget} | {sum(row['top_k_hit'] for row in sample)}/164 | "
                         f"{sum(row['budget_hit'] for row in sample)}/164 | {all_cases}/129 | "
                         f"{sum(row['strict_budget_hit'] for row in sample)}/164 | "
                         f"{statistics.mean(row['coverage_budget'] for row in sample):.3f} | +{wins} / −{losses} |")
    lines += ["", "## Где меняется результат", "",
              "При неизменном порядке увеличение top-K с тем же бюджетом сохраняет ранее "
              "рассмотренные элементы. Увеличение бюджета может также впустить более ранний "
              "длинный блок и вытеснить поздний короткий: жадная упаковка не обязана быть "
              "монотонной. Это результат прежнего ранжирования, а не оценка качества "
              "ответа генератора.", "",
              "| Top-K / токенов | Ст. 42 ч. 2 и её пункты | Ст. 31 ч. 6 | Ст. 7 ч. 3 | Групп с новым попаданием |",
              "|---|---:|---:|---:|---:|"]
    for top_k in TOP_K:
        for token_budget in TOKEN_BUDGETS:
            sample = [row for row in rows if row["top_k"] == top_k and row["token_budget"] == token_budget]
            cells = []
            for suffix in (":art.42:ch.2", ":art.31:ch.6", ":art.7:ch.3"):
                target = [row for row in sample if row["gold_norm_id"].endswith(suffix)
                          or suffix == ":art.42:ch.2" and ":art.42:ch.2:p." in row["gold_norm_id"]]
                cells.append(f"{sum(row['budget_hit'] for row in target)}/{len(target)}")
            changed_groups = {row["case_group_id"] for row in sample
                              if row["budget_hit"] and not baseline[row["case_id"], row["gold_norm_id"]]["budget_hit"]}
            lines.append(f"| {top_k}/{token_budget} | " + " | ".join(cells) + f" | {len(changed_groups)} |")
    lines += ["", "## Парная оценка по группам", "",
              "Разница — средняя доля найденных норм на кейс относительно 20/3000; "
              "95% bootstrap ДИ пересчитывает группы кейсов, 3000 повторов.", "",
              "| Top-K / токенов | Разница и 95% ДИ |",
              "|---|---:|"]
    base_values = [statistics.mean(row["budget_hit"] for row in rows
                                   if row["case_id"] == case_id and (row["top_k"], row["token_budget"]) == BASELINE)
                   for case_id in case_ids]
    for top_k in TOP_K:
        for token_budget in TOKEN_BUDGETS:
            if (top_k, token_budget) == BASELINE:
                continue
            values = [statistics.mean(row["budget_hit"] for row in rows
                                      if row["case_id"] == case_id and row["top_k"] == top_k
                                      and row["token_budget"] == token_budget) for case_id in case_ids]
            ci = paired_group_bootstrap(base_values, values, [groups[case_id] for case_id in case_ids], samples=3000)
            lines.append(f"| {top_k}/{token_budget} | {ci.mean_delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}] |")
    lines += ["", "## Вывод", "",
              "При неизменном ранжировании лимит 40 чанков / 5000 оценочных токенов "
              "даёт 89/164 норм в бюджете вместо 77/164 при 20/3000: 12 новых попаданий, "
              "без потерь в этом прогоне. Все 12 относятся к ч. 2 ст. 42 и её пунктам; "
              "ч. 6 ст. 31 остаётся 2/13, ч. 3 ст. 7 — 0/9. "
              "Один только рост бюджета до 5000 при прежнем top-20 даёт 84/164. "
              "Таким образом, большие лимиты помогают данной длинной части, но не решают "
              "общее ранжирование. Числа отражают прокси `ceil(символы/3)` и наличие нормы "
              "в контексте; качество ответа генератора с более длинным контекстом здесь "
              "не измерялось. Вариант 40/5000 выбран после просмотра этого же dev; "
              "повторения одной правовой нормы не подтверждают перенос эффекта на другие сюжеты.", "", "## Воспроизведение", "", "```bash",
              ".venv/bin/python scripts/eval_hierarchy_context_caps_dev_v2.py",
              ".venv/bin/python scripts/eval_hierarchy_context_caps_dev_v2.py --report-only",
              "```", "",
              "Покейсовые ID контекста и попадания: gitignored "
              "`data/analysis/hierarchy_context_caps_dev_gold_v2.json`.", "",
              "Зафиксированные входы и контрольные трассы:", ""]
    for key, value in state["meta"]["input_sha256"].items():
        lines.append(f"- `{key}`: `{value}`")
    for key in ("audited_cases_sha256", "article_ranking_sha256", "child_corpus_fingerprint",
                "hierarchy_trace_sha256", "evidence_trace_sha256"):
        lines.append(f"- `{key}`: `{state['meta'][key]}`")
    lines.append("")
    return "\n".join(lines)


def verify_saved_state(state: dict) -> None:
    _, _, _, chunks, _, meta = v2.load_audited(hierarchy.input_args())
    hierarchy.verify_saved_state(json.loads(hierarchy.TRACE.read_text(encoding="utf-8")))
    expected = {"input_sha256": meta["input_sha256"],
                "audited_cases_sha256": meta["audited_cases_sha256"],
                "article_ranking_sha256": base.sha256(hierarchy.input_args().article_ranking),
                "child_corpus_fingerprint": corpus_fingerprint(chunks),
                "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                "evidence_trace_sha256": base.sha256(evidence.TRACE),
                "top_k": list(TOP_K), "token_budgets": list(TOKEN_BUDGETS),
                "query_variant": "argument_claim", "model": DENSE_MODEL,
                "baseline_case_checks": 129, "token_estimator": "ceil(characters/3)"}
    if any(state["meta"].get(key) != value for key, value in expected.items()):
        raise ValueError("cap trace differs from frozen inputs")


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
