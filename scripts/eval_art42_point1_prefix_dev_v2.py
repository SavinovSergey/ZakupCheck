#!/usr/bin/env python3
"""Ablate corpus-derived search prefixes for art. 42 part 2 point 1 on frozen dev.

Only the search representation of one m700 child changes. Evidence text, IDs,
article shortlist, parent text, queries and diagnostic context budget stay fixed.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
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
from index.dense import DenseIndex, SentenceTransformerEncoder, corpus_fingerprint, normalize
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

TARGET = "44FZ:2026-08-04:art.42:ch.2:p.1"
TRACE = hierarchy.ANALYSIS / "art42_point1_prefix_dev_gold_v2.json"
REPORT = hierarchy.ROOT / "evals/reports/art42_point1_prefix_dev_gold_v2.md"
VARIANTS = ("baseline", "heading", "heading_reference", "heading_reference_rule")


def prefixes(units: dict) -> dict[str, str]:
    article = units[TARGET.split(":ch.", 1)[0]]
    part = units[TARGET.rsplit(":p.", 1)[0]]
    referenced = units[TARGET.replace("art.42:ch.2:p.1", "art.33")]
    rule = units[TARGET.replace("art.42:ch.2:p.1", "art.33:ch.1:p.1")]
    lead = part.text.split("\n", 1)[0]
    first_rule = rule.text.split(". ", 1)[0] + "."
    heading = f"Статья 42. {article.title}\n{lead}\n"
    reference = f"Статья 33. {referenced.title}\n"
    return {
        "baseline": "",
        "heading": heading,
        "heading_reference": heading + reference,
        "heading_reference_rule": heading + reference + first_rule + "\n",
    }


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    cases_by_id = {case["case_id"]: case for case in cases}
    primary = {case_id: gold for case_id, case in cases_by_id.items()
               if base.gold_cohort(gold := base.resolved_gold_units(case, units)) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev v2 cohort changed")
    target_indices = [i for i, chunk in enumerate(chunks) if TARGET in chunk.norm_ids]
    if len(target_indices) != 1:
        raise ValueError(f"expected one target child, got {target_indices}")
    target_index = target_indices[0]
    target_chunk = chunks[target_index]
    parent_chunks, chunk_parents, parent_index, children = hierarchy.parent_units(chunks, units)
    target_parent = chunk_parents[target_index]
    if len(children[target_parent]) < 2:
        raise ValueError("target parent unexpectedly has one child")
    encoder = SentenceTransformerEncoder(str(hierarchy.ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=hierarchy.ANALYSIS / "dense_exact_norm_m700",
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    prefix_map = prefixes(units)
    search_texts = {name: prefix + target_chunk.text for name, prefix in prefix_map.items()}
    alternate_vectors = normalize(encoder.encode([search_texts[name] for name in VARIANTS[1:]], prefix=""))
    embeddings = {"baseline": dense._vectors[target_index]}
    embeddings.update(zip(VARIANTS[1:], alternate_vectors, strict=True))
    parent_bm25 = BM25Okapi([tokenize(chunk.text) or ["_empty"] for chunk in parent_chunks])
    baseline_local = {key: Bm25Index([chunks[i] for i in indices]) for key, indices in children.items()}
    local_indexes = {"baseline": baseline_local}
    for name in VARIANTS[1:]:
        changed = target_chunk.model_copy(update={"text": search_texts[name]})
        local_indexes[name] = dict(baseline_local)
        local_indexes[name][target_parent] = Bm25Index(
            [changed if i == target_index else chunks[i] for i in children[target_parent]])
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        by_article[article_key(chunk.norm_ids[0])].append(i)
    query_items = [(row["case_id"], base.paired_queries(row["blind_query"])["argument_claim"])
                   for row in queries if row["case_id"] in primary]
    vectors = normalize(encoder.encode([query for _, query in query_items], prefix=DENSE_QUERY_PREFIX))
    previous_hierarchy = json.loads(hierarchy.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(previous_hierarchy)
    previous_evidence = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if (previous_evidence["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)
            or previous_evidence["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]):
        raise ValueError("evidence trace does not match frozen inputs")
    direct_reference = {row["case_id"]: row for row in previous_hierarchy["rows"]
                        if row["variant"] == "argument_claim" and row["method"] == "parent_lexical"}
    combined_reference = {row["case_id"]: row for row in previous_evidence["rows"]
                          if row["variant"] == "argument_claim" and row["method"] == "combined"}
    rows = []
    checks = 0
    for (case_id, query), vector in zip(query_items, vectors, strict=True):
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        candidates = sorted(i for article in article_order[:10] for i in by_article.get(article, []))
        candidate_parents = {chunk_parents[i] for i in candidates}
        parent_lexical = parent_bm25.get_scores(tokenize(query))
        original_dense_scores = dense._vectors @ vector
        for variant in VARIANTS:
            dense_scores = original_dense_scores.copy()
            dense_scores[target_index] = float(embeddings[variant] @ vector)
            max_child = np.array([max(float(dense_scores[i]) for i in children[key])
                                  for key in parent_index], dtype=np.float32)
            parent_order = hierarchy.rank_parents(candidate_parents, parent_index, parent_lexical,
                                                  np.zeros(len(parent_index)), max_child)["parent_lexical"]
            child_orders = hierarchy.local_child_orders(
                query, dense_scores, {key: children[key] for key in candidate_parents}, local_indexes[variant])
            if target_index in candidates:
                local_rank = child_orders[target_parent].index(target_index) + 1
                parent_rank = parent_order.index(target_parent) + 1
            else:
                local_rank = parent_rank = None
            direct = hierarchy.traverse_children(parent_order, child_orders)
            bridged = evidence.reference_bridge(direct, parent_order, child_orders,
                                                chunks, units, article_order)
            rankings = {
                "direct": [chunks[i] for i in direct],
                "combined": evidence.expand_one_part(bridged, chunks, chunk_parents, units),
            }
            for stage, ranked in rankings.items():
                selected = ranked[:base.MAX_CHUNKS]
                packed = base.budget_pack(ranked)
                selected_ids = [chunk.chunk_id for chunk in selected]
                packed_ids = [chunk.chunk_id for chunk in packed]
                if variant == "baseline":
                    reference = (direct_reference if stage == "direct" else combined_reference)[case_id]
                    if (selected_ids != reference["selected_chunk_ids"]
                            or packed_ids != reference["budget_chunk_ids"]):
                        raise ValueError(f"baseline changed: {case_id}/{stage}")
                    checks += 1
                for gold in primary[case_id]:
                    rows.append({
                        "case_id": case_id, "case_group_id": cases_by_id[case_id]["case_group_id"],
                        "gold_norm_id": gold.norm_id, "variant": variant, "stage": stage,
                        "article_rank": article_order.index(article_key(gold.norm_id)) + 1,
                        "target_local_rank": local_rank, "target_parent_rank": parent_rank,
                        "target_direct_rank": direct.index(target_index) + 1 if target_index in candidates else None,
                        "target_bridged_rank": bridged.index(target_index) + 1 if target_index in candidates else None,
                        "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
                        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
                        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                        "selected_chunk_ids": selected_ids, "budget_chunk_ids": packed_ids,
                    })
    if checks != 258 or len(rows) != 164 * len(VARIANTS) * 2:
        raise ValueError("incomplete prefix experiment")
    return {"meta": {"split": "dev", "gold_version": "claim_specific_dev_v2",
                     "query_variant": "argument_claim", "target_norm_id": TARGET,
                     "target_chunk_id": target_chunk.chunk_id,
                     "prefixes": prefix_map,
                     "prefix_sha256": {name: hashlib.sha256(value.encode()).hexdigest()
                                       for name, value in prefix_map.items()},
                     "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "article_ranking_sha256": base.sha256(hierarchy.input_args().article_ranking),
                     "child_corpus_fingerprint": corpus_fingerprint(chunks),
                     "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "model": DENSE_MODEL, "query_prefix": DENSE_QUERY_PREFIX,
                     "document_prefix": "", "baseline_case_checks": checks,
                     "budget_max_chunks": base.MAX_CHUNKS, "budget_tokens": base.TOKEN_BUDGET},
            "rows": rows}


def render(state: dict) -> str:
    rows = state["rows"]
    lookup = {(row["case_id"], row["gold_norm_id"], row["stage"], row["variant"]): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate rows")
    case_ids = sorted({row["case_id"] for row in rows})
    groups = {case_id: next(row["case_group_id"] for row in rows if row["case_id"] == case_id)
              for case_id in case_ids}
    target_cases = sorted({row["case_id"] for row in rows if row["gold_norm_id"] == TARGET})
    lines = ["# Поисковая приставка к п. 1 ч. 2 ст. 42 · dev gold v2", "",
             "Сравниваются только поисковые представления одного m700 чанка. Заголовок ст. 42, "
             "вводная фраза ч. 2, заголовок отсылочной ст. 33 и первое правило п. 1 ч. 1 ст. 33 "
             "взяты из зафиксированного корпуса. Приставки не попадают в цитату и не меняют "
             "размер диагностического контекста. Статьи top-10, родительские тексты, запросы "
             "`argument_claim`, остальные чанки и ранжирование сохранены. Gold используется только "
             "для оценки. Holdout и рабочий pipeline не затронуты.", "",
             f"Когорта: 129 кейсов, 164 точные нормы; целевой пункт размечен в {len(target_cases)} кейсах. "
             "Контекст: 20 элементов / 3000 оценочных токенов. Baseline совпал с предыдущими "
             f"трассами в {state['meta']['baseline_case_checks']} сравнениях кейс × стадия.", "",
             "| Приставка | Локальный top-3 цели | Цель direct @20 | Цель combined @20 | Цель в бюджете | Все нормы в бюджете | Все нормы кейса | + / − по нормам |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        combined = [row for row in rows if row["variant"] == variant and row["stage"] == "combined"]
        direct = [row for row in rows if row["variant"] == variant and row["stage"] == "direct"]
        target_combined = [row for row in combined if row["gold_norm_id"] == TARGET]
        target_direct = [row for row in direct if row["gold_norm_id"] == TARGET]
        all_cases = sum(all(row["budget_hit"] for row in combined if row["case_id"] == case_id)
                        for case_id in case_ids)
        wins = sum(row["budget_hit"] and not lookup[(row["case_id"], row["gold_norm_id"], "combined", "baseline")]["budget_hit"]
                   for row in combined)
        losses = sum(not row["budget_hit"] and lookup[(row["case_id"], row["gold_norm_id"], "combined", "baseline")]["budget_hit"]
                     for row in combined)
        local = sum(row["target_local_rank"] is not None and row["target_local_rank"] <= 3
                    for row in target_combined)
        lines.append(f"| `{variant}` | {local}/{len(target_cases)} | "
                     f"{sum(row['top20_hit'] for row in target_direct)}/{len(target_cases)} | "
                     f"{sum(row['top20_hit'] for row in target_combined)}/{len(target_cases)} | "
                     f"{sum(row['budget_hit'] for row in target_combined)}/{len(target_cases)} | "
                     f"{sum(row['budget_hit'] for row in combined)}/164 | {all_cases}/129 | +{wins} / −{losses} |")
    lines += ["", "## Изменившиеся целевые кейсы", "",
              "| Приставка | Новые попадания в бюджет | Потерянные попадания | Медиана локального ранга | Медиана глобального ранга до моста |",
              "|---|---|---|---:|---:|"]
    for variant in VARIANTS[1:]:
        sample = [row for row in rows if row["variant"] == variant and row["stage"] == "combined"
                  and row["gold_norm_id"] == TARGET]
        wins = [row["case_id"] for row in sample if row["budget_hit"] and not lookup[(row["case_id"], TARGET, "combined", "baseline")]["budget_hit"]]
        losses = [row["case_id"] for row in sample if not row["budget_hit"] and lookup[(row["case_id"], TARGET, "combined", "baseline")]["budget_hit"]]
        local = [row["target_local_rank"] for row in sample if row["target_local_rank"] is not None]
        global_rank = [row["target_direct_rank"] for row in sample if row["target_direct_rank"] is not None]
        lines.append(f"| `{variant}` | {', '.join(wins) or '—'} | {', '.join(losses) or '—'} | "
                     f"{statistics.median(local):g} | {statistics.median(global_rank):g} |")
    lines += ["", "## Оценка эффекта", "",
              "Разница с baseline в доле найденных норм в бюджете. 95% интервалы получены парным "
              "bootstrap с повторной выборкой групп кейсов (10 000 повторов); они показывают "
              "неустойчивость эффекта на небольшом dev-срезе.", "",
              "| Приставка | Целевой пункт: разница [95% ДИ] | Все нормы: разница [95% ДИ] |",
              "|---|---:|---:|"]
    for variant in VARIANTS[1:]:
        cells = []
        for target_only in (True, False):
            sample = [row for row in rows if row["variant"] == variant and row["stage"] == "combined"
                      and (not target_only or row["gold_norm_id"] == TARGET)]
            baseline_values = [lookup[(row["case_id"], row["gold_norm_id"], "combined", "baseline")]["budget_hit"]
                               for row in sample]
            interval = paired_group_bootstrap(baseline_values, [row["budget_hit"] for row in sample],
                                              [row["case_group_id"] for row in sample])
            cells.append(f"{interval.mean_delta:+.3f} [{interval.low:+.3f}; {interval.high:+.3f}]")
        lines.append(f"| `{variant}` | {cells[0]} | {cells[1]} |")
    lines += ["", "## Вывод", "",
              "Шапка и название отсылочной статьи сами по себе не помогают: обе версии дают "
              "9/32 целевых норм в бюджете вместо 10/32 и 74/164 по всей когорте вместо 77/164. "
              "Добавление первого содержательного правила ст. 33 улучшает локальный top-3 "
              "с 17/32 до 28/32, combined top-20 с 12/32 до 17/32 и бюджет с 10/32 до 13/32. "
              "Это четыре новых попадания и одна потеря по целевому пункту; по остальным нормам "
              "изменений в бюджете нет. Интервалы bootstrap пересекают ноль, поэтому эффект "
              "пока недостаточно устойчив для замены рабочего поиска. Проверенный механизм — "
              "обогащение короткой отсылки содержанием её источника, а не один заголовок. "
              "Следующий осмысленный тест — применять одинаковое правило к коротким отсылочным "
              "пунктам всего корпуса на отдельном dev-срезе и проверить вытеснение других норм.", "",
              "## Поисковые приставки", ""]
    for variant in VARIANTS[1:]:
        lines += [f"### `{variant}`", "", "```text", state["meta"]["prefixes"][variant].rstrip(), "```", ""]
    lines += ["## Воспроизведение", "", "```bash", ".venv/bin/python scripts/eval_art42_point1_prefix_dev_v2.py", "```", "",
              f"Корпус m700 fingerprint: `{state['meta']['child_corpus_fingerprint']}`. "
              f"Рейтинг статей SHA-256: `{state['meta']['article_ranking_sha256']}`. "
              f"Аудит кейсов SHA-256: `{state['meta']['audited_cases_sha256']}`. "
              f"Модель: `{state['meta']['model']}`. "
              "Полная покейсовая таблица с рангами и списками чанков сохраняется в "
              "`data/analysis/art42_point1_prefix_dev_gold_v2.json`.", ""]
    lines += ["Хеши входных файлов:", ""]
    for key, value in state["meta"]["input_sha256"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    state = evaluate()
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    TRACE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(state), encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
