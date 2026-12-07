#!/usr/bin/env python3
"""Compare fixed rank-combination rules for frozen article/part/chunk retrieval."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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

TRACE = hierarchy.ANALYSIS / "parent_child_merge_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/parent_child_merge_dev_gold_v2.md"
WEIGHTS = {
    "rank_sum": (1, 1, 0),
    "parent_2x": (2, 1, 0),
    "child_2x": (1, 2, 0),
    "article_prior": (1, 1, 1),
}
STAGES = ("direct", "combined")


def merge_order(parent_order: list[str], child_orders: dict[str, list[int]],
                chunks: list, units: dict, article_order: list[str],
                weights: tuple[int, int, int], *, bridge: bool) -> list[int]:
    """Use frozen ordinal ranks; optional bridge preserves its 3-hop rule."""
    wp, wc, wa = weights
    parent_rank = {key: rank for rank, key in enumerate(parent_order, 1)}
    article_rank = {key: rank for rank, key in enumerate(article_order[:10], 1)}
    scored = []
    for parent, indices in child_orders.items():
        p = parent_rank[parent]
        a = article_rank[article_key(parent)]
        for c, index in enumerate(indices, 1):
            direct = wp * p + wc * c + wa * a
            merged = direct
            if bridge:
                unit = units[chunks[index].norm_ids[0]]
                if unit.level == "point" and len(unit.text) <= 240:
                    reference = hierarchy.REF_PATTERN.search(unit.text)
                    if reference:
                        ref_rank = article_rank.get("art." + reference.group(1))
                        if ref_rank is not None:
                            merged = min(direct, wp * (ref_rank + 3) + wc * c + wa * a)
            scored.append((merged, direct, p, c, index))
    scored.sort()
    return [index for *_, index in scored]


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    hierarchy_state = json.loads(hierarchy.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(hierarchy_state)
    evidence_state = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if (evidence_state["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)
            or evidence_state["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]):
        raise ValueError("evidence trace does not match frozen inputs")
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
    old_combined = {row["case_id"]: row for row in evidence_state["rows"]
                    if row["variant"] == "argument_claim" and row["method"] == "combined"}
    rows = []
    baseline_checks = 0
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
        child_orders = hierarchy.local_child_orders(query, dense_scores,
                                                     {key: children[key] for key in parents}, local_bm25)
        for method, weights in WEIGHTS.items():
            for stage in STAGES:
                order = merge_order(parent_order, child_orders, chunks, units, article_order,
                                    weights, bridge=stage == "combined")
                ranked = ([chunks[index] for index in order] if stage == "direct" else
                          evidence.expand_one_part(order, chunks, chunk_parents, units))
                selected = ranked[:base.MAX_CHUNKS]
                packed = base.budget_pack(ranked)
                selected_ids = [chunk.chunk_id for chunk in selected]
                packed_ids = [chunk.chunk_id for chunk in packed]
                if method == "rank_sum":
                    reference = old_direct[case_id] if stage == "direct" else old_combined[case_id]
                    if selected_ids != reference["selected_chunk_ids"] or packed_ids != reference["budget_chunk_ids"]:
                        raise ValueError(f"baseline changed: {case_id}/{stage}")
                    baseline_checks += 1
                for gold in primary[case_id]:
                    rows.append({
                        "case_id": case_id, "case_group_id": case_by_id[case_id]["case_group_id"],
                        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                        "article_rank": article_order.index(article_key(gold.norm_id)) + 1,
                        "method": method, "stage": stage,
                        "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
                        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
                        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                        "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                        "selected_chunk_ids": selected_ids,
                        "budget_chunk_ids": packed_ids,
                    })
    if baseline_checks != 129 * len(STAGES) or len(rows) != 164 * len(WEIGHTS) * len(STAGES):
        raise ValueError("merge experiment is incomplete")
    return {"meta": {"split": "dev", "gold_version": "claim_specific_dev_v2",
                     "query_variant": "argument_claim", "weights": WEIGHTS,
                     "stages": STAGES, "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "baseline_case_checks": baseline_checks,
                     "max_chunks": base.MAX_CHUNKS, "token_budget": base.TOKEN_BUDGET},
            "rows": rows}


def render(state: dict) -> str:
    rows = state["rows"]
    methods = list(state["meta"]["weights"])
    if len(rows) != 164 * len(methods) * len(STAGES):
        raise ValueError("incomplete trace")
    by_key = {(row["case_id"], row["gold_norm_id"], row["method"], row["stage"]): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("duplicate rows")
    case_ids = sorted({row["case_id"] for row in rows})
    groups = {case_id: next(row["case_group_id"] for row in rows if row["case_id"] == case_id)
              for case_id in case_ids}
    baseline = {(case_id, norm_id): row for (case_id, norm_id, method, stage), row in by_key.items()
                if method == "rank_sum" and stage == "combined"}
    lines = ["# Как объединять ранги части и чанка · dev gold v2", "",
             "Сохранены те же frozen top-10 статей, 129 запросов `argument + claim`, родительский "
             "`parent_lexical` (BM25 полной части + максимум dense по детям), локальные BM25+dense RRF "
             "и корпус m700. Gold используется только для оценки. Меняется только формула "
             "объединения **порядковых рангов**: `p` — место части среди кандидатов, `c` — место "
             "чанка внутри части, `a` — место статьи в зафиксированной выдаче. "
             "Мост отсылки в `combined` применяет те же коэффициенты: вместо `p` подставляет "
             "`ранг упомянутой статьи + 3`. Затем, как раньше, заменяет детей первой подходящей части "
             "полной цитатой и укладывает top-20 в 3000 диагностических токенов. "
             "Иерархический и combined baseline воспроизведены покейсово; holdout и рабочий pipeline "
             "не затронуты.", "",
             "| Метод | Формула | Прямой @20 | Прямой бюджет | Combined @20 | Combined бюджет | Все нормы кейса | + / − к baseline |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    summaries = {}
    for method in methods:
        direct = [row for row in rows if row["method"] == method and row["stage"] == "direct"]
        combined = [row for row in rows if row["method"] == method and row["stage"] == "combined"]
        if len(direct) != 164 or len(combined) != 164:
            raise ValueError("method cohort changed")
        all_cases = sum(all(row["budget_hit"] for row in combined if row["case_id"] == case_id)
                        for case_id in case_ids)
        wins = sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                   for row in combined)
        losses = sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                     for row in combined)
        summaries[method] = {"direct_top20": sum(row["top20_hit"] for row in direct),
                             "direct_budget": sum(row["budget_hit"] for row in direct),
                             "combined_top20": sum(row["top20_hit"] for row in combined),
                             "combined_budget": sum(row["budget_hit"] for row in combined),
                             "all_cases": all_cases, "wins": wins, "losses": losses}
        w = state["meta"]["weights"][method]
        formula = " + ".join(f"{weight}·{symbol}" for weight, symbol in zip(w, "pca") if weight)
        lines.append(f"| `{method}` | `{formula}` | {summaries[method]['direct_top20']}/164 | "
                     f"{summaries[method]['direct_budget']}/164 | "
                     f"{summaries[method]['combined_top20']}/164 | "
                     f"{summaries[method]['combined_budget']}/164 | "
                     f"{all_cases}/129 | +{wins} / −{losses} |")
    lines += ["", "## Где меняется результат после моста и полного текста", "",
              "| Метод | Ст. 42 ч. 2 п. 1 | Ст. 31 ч. 6 | Ст. 7 ч. 3 | Строгий ID | Среднее покрытие |",
              "|---|---:|---:|---:|---:|---:|"]
    targets = {"42.2.1": ":art.42:ch.2:p.1", "31.6": ":art.31:ch.6", "7.3": ":art.7:ch.3"}
    for method in methods:
        subset = [row for row in rows if row["method"] == method and row["stage"] == "combined"]
        hits = []
        for suffix in targets.values():
            sample = [row for row in subset if row["gold_norm_id"].endswith(suffix)]
            hits.append(f"{sum(row['budget_hit'] for row in sample)}/{len(sample)}")
        lines.append(f"| `{method}` | " + " | ".join(hits) + " | "
                     f"{sum(row['strict_budget_hit'] for row in subset)}/164 | "
                     f"{statistics.mean(row['coverage_budget'] for row in subset):.3f} |")
    lines += ["", "## Что именно изменилось", "",
              "`child_2x` без моста и расширения не изменил число норм в бюджете: "
              f"{summaries['rank_sum']['direct_budget']} → {summaries['child_2x']['direct_budget']}/164. "
              "В `combined` он добавил две нормы и потерял одну. Оба выигрыша — "
              "п. 1 ч. 2 ст. 42 (`202600120047002343`, `202600134025002408`): "
              "они уже были в общем top-20, но не помещались в бюджет. "
              "В первом случае полная ч. 2 переместилась с позиции 15 на 9; "
              "во втором в top-20 вернулся собственный короткий m700 чанк пункта. "
              "Потеря — п. 1 ч. 1 ст. 33 (`202600170549002368`): "
              "норма остаётся в top-20, но выпадает из бюджета. "
              "Значит, небольшой выигрыш связан главным образом с упаковкой после расширения, "
              "а не с устранением основной проблемы ранжирования.", "",
              "Усиление ранга части (`parent_2x`) теряет 12 норм без новых находок; "
              "добавление ранга статьи (`article_prior`) даёт 3 выигрыша и 13 потерь. "
              "Шесть потерь `article_prior` по п. 4 ч. 2 ст. 42 — одна группа похожих извещений. "
              "Поэтому одних глобальных коэффициентов рангов недостаточно для устойчивого улучшения.", ""]
    lines += ["", "## Парная оценка по группам кейсов", "",
              "Разница — средняя доля найденных норм на кейс относительно `rank_sum/combined`; "
              "95% bootstrap ДИ пересчитывает группы кейсов, а не отдельные повторяющиеся метки.", "",
              "| Метод | Разница и 95% ДИ | Групп с выигрышем / потерей |",
              "|---|---:|---:|"]
    base_values = [statistics.mean(row["budget_hit"] for row in rows
                                   if row["case_id"] == case_id and row["method"] == "rank_sum"
                                   and row["stage"] == "combined") for case_id in case_ids]
    for method in methods[1:]:
        values = [statistics.mean(row["budget_hit"] for row in rows
                                  if row["case_id"] == case_id and row["method"] == method
                                  and row["stage"] == "combined") for case_id in case_ids]
        ci = paired_group_bootstrap(base_values, values, [groups[case_id] for case_id in case_ids],
                                    samples=3000)
        wins = len({groups[case_id] for case_id, old, new in zip(case_ids, base_values, values)
                    if new > old})
        losses = len({groups[case_id] for case_id, old, new in zip(case_ids, base_values, values)
                      if new < old})
        lines.append(f"| `{method}` | {ci.mean_delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}] | "
                     f"{wins} / {losses} |")
    lines += ["", "## Вывод", "",
              "Удвоение веса дочернего ранга даёт лишь +1/164 в итоговом бюджете "
              "(78 против 77), а 95% ДИ включает ноль. Прямая выдача остаётся 66/164. "
              "Удвоение родителя и добавление ранга статьи ухудшают результат. "
              "Текущая сумма рангов остаётся контролем; следующий содержательный вариант "
              "должен проверять не только веса, но и сохранение короткого точного чанка "
              "при расширении части, а также связь оценки части с её лучшим релевантным потомком. "
              "Этот вывод относится к dev и не служит основанием для изменения рабочего pipeline."]
    lines += ["", "## Воспроизведение", "", "```bash",
              ".venv/bin/python scripts/eval_parent_child_merge_dev_v2.py",
              ".venv/bin/python scripts/eval_parent_child_merge_dev_v2.py --report-only", "```", "",
              "Покейсовые top-20, бюджет и все выбранные ID: gitignored "
              "`data/analysis/parent_child_merge_dev_gold_v2.json`. "
              f"Проверено {state['meta']['baseline_case_checks']} baseline case/stage сравнений.", "",
              "SHA-256 входов и опорных трасс:", ""]
    for key, value in state["meta"]["input_sha256"].items():
        lines.append(f"- `{key}`: `{value}`")
    for key in ("audited_cases_sha256", "hierarchy_trace_sha256", "evidence_trace_sha256"):
        lines.append(f"- `{key}`: `{state['meta'][key]}`")
    return "\n".join(lines) + "\n"


def verify_saved_state(state: dict) -> None:
    """Prevent report-only from mixing an old trace with changed frozen inputs."""
    _, _, _, _, _, meta = v2.load_audited(hierarchy.input_args())
    saved = state["meta"]
    expected = {"input_sha256": meta["input_sha256"],
                "audited_cases_sha256": meta["audited_cases_sha256"],
                "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                "evidence_trace_sha256": base.sha256(evidence.TRACE)}
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("merge trace differs from current frozen inputs")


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
