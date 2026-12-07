#!/usr/bin/env python3
"""Test full-part evidence and legal cross-reference bridging on frozen dev v2.

Neither intervention reads gold labels. The frozen article top-10 and m700
children are the same as in the parent/child experiment. A full-part evidence
block is made from the exact source span and carries only IDs of norms whose
complete spans it contains.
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

from index.bm25 import Bm25Index, tokenize
from index.chunking_roles import covered_fraction
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key
from schemas.corpus import Chunk
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

ANALYSIS = hierarchy.ANALYSIS
TRACE = ANALYSIS / "parent_child_evidence_dev_gold_v2.json"
REPORT = hierarchy.ROOT / "evals/reports/parent_child_evidence_dev_gold_v2.md"
METHODS = ("parent_lexical", "reference_bridge", "citation_expand", "combined")
MAX_PARENT_COST = 1000  # same ceil(chars/3) estimate as the diagnostic pack


def reference_bridge(order: list[int], parent_order: list[str], child_orders: dict[str, list[int]],
                     chunks: list[Chunk], units: dict, article_order: list[str]) -> list[int]:
    """Use a referenced article's frozen rank as a second path to a short point.

The fixed +3 hop cost keeps a directly found part preferable to an equally
ranked cross-reference. No corpus IDs or gold labels are singled out.
    """
    parent_rank = {key: rank for rank, key in enumerate(parent_order, 1)}
    article_rank = {key: rank for rank, key in enumerate(article_order[:10], 1)}
    scores = {}
    for parent, indices in child_orders.items():
        for child_rank, index in enumerate(indices, 1):
            direct = parent_rank[parent] + child_rank
            child = chunks[index]
            unit = units[child.norm_ids[0]]
            bridge = direct
            if unit.level == "point" and len(unit.text) <= 240:
                reference = hierarchy.REF_PATTERN.search(unit.text)
                if reference:
                    referred_rank = article_rank.get("art." + reference.group(1))
                    if referred_rank is not None:
                        bridge = min(direct, referred_rank + child_rank + 3)
            scores[index] = (bridge, direct, parent_rank[parent], child_rank, index)
    if set(scores) != set(order):
        raise ValueError("bridge changed the candidate pool")
    return sorted(order, key=lambda index: scores[index])


def full_part_evidence(parent: str, units: dict) -> Chunk | None:
    unit = units[parent]
    if unit.level != "part" or math.ceil(len(unit.text) / 3) > MAX_PARENT_COST:
        return None
    descendant_ids = sorted((child.norm_id for child in units.values()
                             if child.parent_norm_id == parent
                             and child.char_start >= unit.char_start
                             and child.char_end <= unit.char_end),
                            key=lambda key: units[key].order)
    if not descendant_ids:
        return None  # a one-chunk part is already available verbatim
    if any(units[child_id].text not in unit.text for child_id in descendant_ids):
        raise ValueError(f"part text does not contain a complete descendant: {parent}")
    return Chunk(chunk_id="full_part:" + parent, edition_id=unit.edition_id,
                 chunking="part", text=unit.text, char_start=unit.char_start,
                 char_end=unit.char_end, norm_ids=[parent, *descendant_ids])


def expand_one_part(order: list[int], chunks: list[Chunk], chunk_parents: list[str],
                    units: dict) -> list[Chunk]:
    """Replace children of the first eligible retrieved part with its full text."""
    chosen = None
    evidence = None
    for index in order:
        parent = chunk_parents[index]
        candidate = full_part_evidence(parent, units)
        if candidate is not None:
            chosen, evidence = parent, candidate
            break
    if chosen is None:
        return [chunks[index] for index in order]
    if any(chunks[index].char_start < evidence.char_start
           or chunks[index].char_end > evidence.char_end
           for index in order if chunk_parents[index] == chosen):
        raise ValueError(f"part evidence does not cover every replaced chunk: {chosen}")
    result = []
    inserted = False
    for index in order:
        if chunk_parents[index] == chosen:
            if not inserted:
                result.append(evidence)
                inserted = True
        else:
            result.append(chunks[index])
    return result


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    cases_by_id = {case["case_id"]: case for case in cases}
    gold_by_case = {case_id: base.resolved_gold_units(case, units) for case_id, case in cases_by_id.items()}
    primary = {case_id: gold for case_id, gold in gold_by_case.items()
               if base.gold_cohort(gold) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev v2 cohort changed")
    parent_chunks, chunk_parents, parent_index, children = hierarchy.parent_units(chunks, units)
    encoder = SentenceTransformerEncoder(str(ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    child_dense = DenseIndex.load_cached(chunks, encoder, cache_dir=ANALYSIS / "dense_exact_norm_m700",
                                         model_name=DENSE_MODEL, max_chunk=700)
    if child_dense is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    child_bm25 = Bm25Index(chunks)
    parent_bm25 = BM25Okapi([tokenize(chunk.text) or ["_empty"] for chunk in parent_chunks])
    local_bm25 = {key: Bm25Index([chunks[i] for i in indices]) for key, indices in children.items()}
    by_article = defaultdict(list)
    for index, chunk in enumerate(chunks):
        by_article[article_key(chunk.norm_ids[0])].append(index)
    query_items = [(row["case_id"], variant, base.paired_queries(row["blind_query"])[variant])
                   for row in queries if row["case_id"] in primary for variant in hierarchy.VARIANTS]
    query_vectors = normalize(encoder.encode([query for _, _, query in query_items], prefix=DENSE_QUERY_PREFIX))
    previous = json.loads(hierarchy.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(previous)
    frozen = {(row["case_id"], row["variant"], row["gold_norm_id"]): row
              for row in previous["rows"] if row["method"] == "parent_lexical"}
    rows = []
    for (case_id, variant, query), vector in zip(query_items, query_vectors, strict=True):
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        candidate_indices = sorted(i for article in article_order[:10] for i in by_article.get(article, []))
        candidate_parents = {chunk_parents[i] for i in candidate_indices}
        dense_scores = child_dense._vectors @ vector
        lexical = parent_bm25.get_scores(tokenize(query))
        max_child = np.array([max(float(dense_scores[i]) for i in children[key])
                              for key in parent_index], dtype=np.float32)
        parent_order = hierarchy.rank_parents(candidate_parents, parent_index, lexical,
                                              np.zeros(len(parent_index)), max_child)["parent_lexical"]
        child_orders = hierarchy.local_child_orders(query, dense_scores,
                                                    {key: children[key] for key in candidate_parents}, local_bm25)
        direct = hierarchy.traverse_children(parent_order, child_orders)
        bridged = reference_bridge(direct, parent_order, child_orders, chunks, units, article_order)
        rankings = {
            "parent_lexical": [chunks[index] for index in direct],
            "reference_bridge": [chunks[index] for index in bridged],
            "citation_expand": expand_one_part(direct, chunks, chunk_parents, units),
            "combined": expand_one_part(bridged, chunks, chunk_parents, units),
        }
        for method, ranked in rankings.items():
            selected = ranked[:base.MAX_CHUNKS]
            packed = base.budget_pack(ranked)
            for gold in primary[case_id]:
                row = {
                    "case_id": case_id, "case_group_id": cases_by_id[case_id]["case_group_id"],
                    "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                    "article_rank": article_order.index(article_key(gold.norm_id)) + 1,
                    "variant": variant, "method": method,
                    "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
                    "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
                    "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                    "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                    "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
                    "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
                    "short_reference": gold.level == "point" and len(gold.text) <= 240
                    and hierarchy.REF_PATTERN.search(gold.text) is not None,
                }
                if method == "parent_lexical":
                    ref = frozen[(case_id, variant, gold.norm_id)]
                    for field in ("top20_hit", "budget_hit", "strict_budget_hit", "coverage_budget",
                                  "selected_chunk_ids", "budget_chunk_ids"):
                        if row[field] != ref[field]:
                            raise ValueError(f"parent baseline differs: {case_id}/{variant}/{gold.norm_id}/{field}")
                rows.append(row)
    if len(rows) != 164 * len(hierarchy.VARIANTS) * len(METHODS):
        raise ValueError("incomplete evidence experiment")
    return {"meta": {"schema_version": 1, "split": "dev", "gold_version": "claim_specific_dev_v2",
                     "input_sha256": meta["input_sha256"], "audited_cases_sha256": meta["audited_cases_sha256"],
                     "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                     "max_parent_cost": MAX_PARENT_COST, "bridge_hop_cost": 3,
                     "budget_max_chunks": base.MAX_CHUNKS, "budget_tokens": base.TOKEN_BUDGET,
                     "methods": list(METHODS), "query_variants": list(hierarchy.VARIANTS)}, "rows": rows}


def render_report(state: dict) -> str:
    rows = state["rows"]
    groups = {(variant, method): [row for row in rows if row["variant"] == variant and row["method"] == method]
              for variant in hierarchy.VARIANTS for method in METHODS}
    if any(len(group) != 164 for group in groups.values()):
        raise ValueError("incomplete evidence trace")
    lines = ["# Цитата целой части и мост короткой отсылки · dev gold v2", "",
             "Сохранены зафиксированные top-10 статей и m700 чанки. База — `parent_lexical` из предыдущего опыта. "
             "`reference_bridge` для короткого пункта с явной отсылкой к статье выбирает лучший из двух "
             "путей: ранг родительской части + локальный ранг чанка либо ранг упомянутой статьи "
             "+ локальный ранг + фиксированная цена перехода 3. "
             "`citation_expand` заменяет дочерние чанки первой выбранной части полным текстом нормы из корпуса, "
             "если он стоит не более 1000 диагностических токенов. Полный текст содержит ID только полностью "
             "содержащихся дочерних норм; source span учитывает также окружающие пробелы. "
             "`combined` применяет оба шага. Ни один шаг не использует gold для поиска.", "",
             "Основная когорта — 129 кейсов / 164 нормы уровня части или пункта. Диагностический бюджет "
             "20 элементов / 3000 токенов; токены оценены как ceil(символы/3), как в исходном опыте. "
             "Holdout, генератор и рабочий pipeline не затронуты.", "",
             "| Запрос | Метод | Норм @20 | Норм в бюджете | Все нормы кейса | Строгий ID | Среднее покрытие |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for variant in hierarchy.VARIANTS:
        for method in METHODS:
            item = hierarchy.summary(groups[(variant, method)])
            lines.append(f"| `{variant}` | `{method}` | {item['top20']}/164 | {item['budget']}/164 | "
                         f"{item['all_cases']}/129 | {item['strict']}/164 | {item['mean_coverage']:.3f} |")
    lines.extend(["", "## По типу нормы · argument + claim", "",
                  "| Метод | Части в бюджете | Части: строгий ID | Части: покрытие | Пункты в бюджете | Короткие отсылки |",
                  "|---|---:|---:|---:|---:|---:|"])
    for method in METHODS:
        sample = groups[("argument_claim", method)]
        parts = [row for row in sample if row["gold_level"] == "part"]
        points = [row for row in sample if row["gold_level"] == "point"]
        refs = [row for row in sample if row["short_reference"]]
        lines.append(f"| `{method}` | {sum(row['budget_hit'] for row in parts)}/58 | "
                     f"{sum(row['strict_budget_hit'] for row in parts)}/58 | "
                     f"{statistics.mean(row['coverage_budget'] for row in parts):.3f} | "
                     f"{sum(row['budget_hit'] for row in points)}/106 | "
                     f"{sum(row['budget_hit'] for row in refs)}/{len(refs)} |")
    baseline = {(row["case_id"], row["gold_norm_id"]): row
                for row in groups[("argument_claim", "parent_lexical")]}
    baseline_by_case = defaultdict(list)
    for row in baseline.values():
        baseline_by_case[row["case_id"]].append(row)
    case_ids = sorted(baseline_by_case)
    group_ids = [baseline_by_case[case_id][0]["case_group_id"] for case_id in case_ids]
    old = [statistics.mean(row["budget_hit"] for row in baseline_by_case[case_id]) for case_id in case_ids]
    lines.extend(["", "## Парная оценка против parent_lexical", "",
                  "95% ДИ: bootstrap по группам кейсов, средняя доля найденных норм на кейс.", "",
                  "| Метод | Вернулось / потерялось | Разница и 95% ДИ |",
                  "|---|---:|---:|"])
    for method in METHODS[1:]:
        sample = groups[("argument_claim", method)]
        by_case = defaultdict(list)
        for row in sample:
            by_case[row["case_id"]].append(row)
        new = [statistics.mean(row["budget_hit"] for row in by_case[case_id]) for case_id in case_ids]
        ci = paired_group_bootstrap(old, new, group_ids, samples=5000, seed=20261202)
        won = sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample)
        lost = sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample)
        lines.append(f"| `{method}` | +{won} / −{lost} | {ci.mean_delta:+.3f} "
                     f"[{ci.low:+.3f}; {ci.high:+.3f}] |")
    lines.extend(["", "## Локализация эффекта", "",
                  "| Метод | Нормы ст. 42 | Остальные нормы | Полные части в бюджете, кейсы | Gold-часть процитирована целиком |",
                  "|---|---:|---:|---:|---:|"])
    for method in METHODS:
        sample = groups[("argument_claim", method)]
        article42 = [row for row in sample if ":art.42:" in row["gold_norm_id"]]
        other = [row for row in sample if ":art.42:" not in row["gold_norm_id"]]
        full_cases = {row["case_id"] for row in sample
                      if any(chunk_id.startswith("full_part:") for chunk_id in row["budget_chunk_ids"])}
        full_gold = sum("full_part:" + row["gold_norm_id"] in row["budget_chunk_ids"]
                        for row in sample if row["gold_level"] == "part")
        lines.append(f"| `{method}` | {sum(row['budget_hit'] for row in article42)}/{len(article42)} | "
                     f"{sum(row['budget_hit'] for row in other)}/{len(other)} | "
                     f"{len(full_cases)}/129 | {full_gold}/58 |")
    combined = groups[("argument_claim", "combined")]
    wins = [row for row in combined if row["budget_hit"]
            and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"]]
    losses = [row for row in combined if not row["budget_hit"]
              and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"]]
    lines.extend(["", f"У combined {len(wins)} выигранных и {len(losses)} потерянных меток; "
                  f"выигрыши относятся к {len({row['gold_norm_id'] for row in wins})} разным нормам "
                  f"и {len({row['case_group_id'] for row in wins})} группам кейсов. "
                  "Все изменения итогового recall сосредоточены в ст. 42; вне её результат не меняется. "
                  "Шесть выигрышей по п. 4 ч. 2 ст. 42 относятся к одной группе похожих извещений. "
                  "Поэтому интервал bootstrap не доказывает переносимость на другие правовые сюжеты.", "",
                  "Полная цитата улучшила строгий ID и покрытие, но сама по себе не подняла recall частей "
                  "(15/58 в обеих строках). Combined даёт 17/58 частей против 21/58 у плоского RRF "
                  "в предыдущем отчёте. Короткая отсылка выросла с 7/32 у parent_lexical до 11/32 "
                  "у одного bridge и 10/32 у combined: расширение контекста иногда вытесняет короткий пункт. "
                  "При этом 32 метки отсылки — повторения одной нормы, а не разные нормы.", "",
                  "## Вывод", "",
                  "Мост через ранжированную статью и полная цитата части совместимы и улучшают попадание "
                  "на dev до 77/164 против 66/164 у parent_lexical и 61/164 у плоского RRF. "
                  "Но эти +11 к иерархии возникают только на ст. 42. Прежде чем менять рабочий retrieval, "
                  "нужно добиться устойчивого выбора нужной части в других статьях и проверить "
                  "качество чтения длинной цитаты генератором. Для выбора метода holdout не использовался."])
    lines.extend(["", "## Воспроизведение", "", "```bash",
                  ".venv/bin/python scripts/eval_parent_child_evidence_dev_v2.py",
                  ".venv/bin/python scripts/eval_parent_child_evidence_dev_v2.py --report-only",
                  "```", "", "Детальные строки и ID контекста: gitignored "
                  "`data/analysis/parent_child_evidence_dev_gold_v2.json`. SHA-256 входов:", ""])
    for name, digest in state["meta"]["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.extend([f"- `audited_cases`: `{state['meta']['audited_cases_sha256']}`",
                  f"- `hierarchy_trace`: `{state['meta']['hierarchy_trace_sha256']}`", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        state = json.loads(TRACE.read_text(encoding="utf-8"))
        hierarchy.verify_saved_state(json.loads(hierarchy.TRACE.read_text(encoding="utf-8")))
        if state["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE):
            raise ValueError("saved evidence trace differs from hierarchy baseline")
    else:
        state = evaluate()
        TRACE.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(render_report(state), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
