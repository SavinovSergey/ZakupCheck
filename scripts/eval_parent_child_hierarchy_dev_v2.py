#!/usr/bin/env python3
"""Evaluate article -> independently indexed part -> local chunk retrieval on dev v2.

No gold label enters search. The article shortlist, law edition, m700 evidence
chunks, query text and context budget match the frozen exact-norm experiment.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize
from index.chunking_roles import covered_fraction
from index.dense import DenseIndex, SentenceTransformerEncoder, corpus_fingerprint, normalize
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key
from schemas.corpus import Chunk
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts.eval_hierarchical_chunks_dev import parent_id, part_id

ANALYSIS = ROOT / "data/analysis"
TRACE = ANALYSIS / "parent_child_hierarchy_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/parent_child_hierarchy_dev_gold_v2.md"
PARENT_CACHE = ANALYSIS / "dense_parent_units_2026_08_04"
VARIANTS = ("argument", "argument_claim")
METHODS = ("flat_rrf", "parent_full", "parent_balanced", "parent_lexical")
REF_PATTERN = re.compile(r"\bв\s+соответствии\s+со\s+стать[её]й\s+(\d+(?:\.\d+)?)", re.IGNORECASE)


def input_args() -> argparse.Namespace:
    return argparse.Namespace(
        queries=ANALYSIS / "article_condition_queries.jsonl",
        combined_cases=ANALYSIS / "simple_scenario_combined.jsonl",
        article_ranking=ANALYSIS / "article23_cards_dev.json",
        edition_dir=base.EDITION,
        audited_cases=v2.AUDITED_CASES,
        audited_meta=ANALYSIS / "simple_scenario_dev_gold_v2.meta.json",
        audit=v2.AUDIT,
    )


def parent_units(chunks: list[Chunk], units: dict) -> tuple[list[Chunk], list[str], dict[str, int], dict[str, list[int]]]:
    """Index full part text as a separate searchable object, with article title."""
    parents = [parent_id(chunk, units) for chunk in chunks]
    parent_keys = sorted(set(parents), key=lambda key: units[key].order)
    parent_index = {key: i for i, key in enumerate(parent_keys)}
    children: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(parents):
        children[key].append(i)
    result = []
    for key in parent_keys:
        unit = units[key]
        # Article titles are looked up by the same edition/article prefix, never by gold.
        article_id = key.split(":ch.", 1)[0]
        article_title = units[article_id].title or "" if article_id in units else ""
        text = f"{article_title}\n{unit.text}" if article_title else unit.text
        result.append(Chunk(chunk_id="parent:" + key, edition_id=unit.edition_id,
                            chunking="part" if unit.level == "part" else "article",
                            text=text, char_start=unit.char_start, char_end=unit.char_end,
                            norm_ids=[key]))
    return result, parents, parent_index, children


def fuse_orders(orders: list[list[str]], *, rrf_k: int = 30) -> list[str]:
    if not orders or any(set(order) != set(orders[0]) for order in orders):
        raise ValueError("parent rankings have different candidate sets")
    scores: dict[str, float] = defaultdict(float)
    for order in orders:
        for rank, key in enumerate(order, 1):
            scores[key] += 1 / (rrf_k + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def rank_parents(candidate: set[str], parent_index: dict[str, int],
                 lexical: np.ndarray, direct_dense: np.ndarray,
                 child_dense: np.ndarray) -> dict[str, list[str]]:
    """Full part BM25 and independent part dense; child max guards long parts."""
    keys = sorted(candidate)
    bm25 = sorted(keys, key=lambda key: (-float(lexical[parent_index[key]]), key))
    dense = sorted(keys, key=lambda key: (-float(direct_dense[parent_index[key]]), key))
    child = sorted(keys, key=lambda key: (-float(child_dense[parent_index[key]]), key))
    return {"parent_full": fuse_orders([bm25, dense, child]),
            "parent_lexical": fuse_orders([bm25, child])}


def balance_articles(parent_order: list[str], article_order: list[str]) -> list[str]:
    """Interleave parts across the fixed top-10 articles without dropping any."""
    by_article = defaultdict(list)
    for key in parent_order:
        by_article[article_key(key)].append(key)
    article_rank = {article: i for i, article in enumerate(article_order[:10], 1)}
    return sorted(parent_order, key=lambda key: (
        by_article[article_key(key)].index(key), article_rank[article_key(key)], key))


def local_child_orders(query: str, dense_scores: np.ndarray, children: dict[str, list[int]],
                       local_bm25: dict[str, Bm25Index]) -> dict[str, list[int]]:
    """Recompute BM25 IDF inside each part, then fuse with local dense ranks."""
    tokens = tokenize(query)
    orders = {}
    for parent, indices in children.items():
        lexical = local_bm25[parent]._bm25.get_scores(tokens)
        bm25_rank = [indices[i] for i in base.ranked_indices(lexical, list(range(len(indices))))]
        dense_rank = base.ranked_indices(dense_scores, indices)
        orders[parent] = base.fuse_indices(dense_rank, bm25_rank)
    return orders


def traverse_children(parent_order: list[str], child_orders: dict[str, list[int]]) -> list[int]:
    """Visit every parent without a hard cap; allow depth and breadth to compete."""
    if len(parent_order) != len(set(parent_order)) or set(parent_order) != set(child_orders):
        raise ValueError("parent order must cover every candidate part once")
    scored = [(parent_rank + child_rank, parent_rank, child_rank, index)
              for parent_rank, parent in enumerate(parent_order, 1)
              for child_rank, index in enumerate(child_orders[parent], 1)]
    scored.sort()
    return [index for _, _, _, index in scored]


def summary(rows: list[dict]) -> dict:
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    return {
        "labels": len(rows), "cases": len(by_case),
        "top20": sum(row["top20_hit"] for row in rows),
        "budget": sum(row["budget_hit"] for row in rows),
        "strict": sum(row["strict_budget_hit"] for row in rows),
        "all_cases": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
        "mean_coverage": statistics.mean(row["coverage_budget"] for row in rows),
    }


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(input_args())
    cases_by_id = {case["case_id"]: case for case in cases}
    gold_by_case = {case_id: base.resolved_gold_units(case, units) for case_id, case in cases_by_id.items()}
    primary = {case_id: gold for case_id, gold in gold_by_case.items() if base.gold_cohort(gold) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev v2 cohort changed")
    parent_chunks, chunk_parents, parent_index, children = parent_units(chunks, units)
    encoder = SentenceTransformerEncoder(str(ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    child_dense = DenseIndex.load_cached(chunks, encoder, cache_dir=ANALYSIS / "dense_exact_norm_m700",
                                         model_name=DENSE_MODEL, max_chunk=700)
    if child_dense is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    parent_dense = DenseIndex.build(parent_chunks, encoder, cache_dir=PARENT_CACHE,
                                    model_name=DENSE_MODEL, max_chunk=0)
    child_bm25 = Bm25Index(chunks)
    parent_bm25 = BM25Okapi([tokenize(chunk.text) or ["_empty"] for chunk in parent_chunks])
    local_bm25 = {key: Bm25Index([chunks[i] for i in indices]) for key, indices in children.items()}
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        by_article[article_key(chunk.norm_ids[0])].append(i)
    query_items = [(row["case_id"], variant, base.paired_queries(row["blind_query"])[variant])
                   for row in queries if row["case_id"] in primary for variant in VARIANTS]
    query_vectors = normalize(encoder.encode([query for _, _, query in query_items], prefix=DENSE_QUERY_PREFIX))
    baseline = {(row["case_id"], row["query_variant"], row["gold_norm_id"]): row
                for row in base.read_jsonl(v2.OUT) if row["cohort"] == "all_specific"
                and row["article_source"] == "predicted_top10" and row["method"] == "rrf"}
    rows = []
    for (case_id, variant, query), vector in zip(query_items, query_vectors, strict=True):
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        candidate_indices = sorted(i for article in article_order[:10] for i in by_article.get(article, []))
        candidate_parents = {chunk_parents[i] for i in candidate_indices}
        bm25_scores = child_bm25._bm25.get_scores(tokenize(query))
        dense_scores = child_dense._vectors @ vector
        bm25_rank = base.ranked_indices(bm25_scores, candidate_indices)
        dense_rank = base.ranked_indices(dense_scores, candidate_indices)
        flat = base.fuse_indices(dense_rank, bm25_rank)
        lexical = parent_bm25.get_scores(tokenize(query))
        direct = parent_dense._vectors @ vector
        max_child = np.array([max(float(dense_scores[i]) for i in children[key])
                              for key in parent_index], dtype=np.float32)
        parent_orders = rank_parents(candidate_parents, parent_index, lexical, direct, max_child)
        parent_orders["parent_balanced"] = balance_articles(parent_orders["parent_full"], article_order)
        rankings = {"flat_rrf": flat}
        child_orders = local_child_orders(query, dense_scores,
                                          {key: children[key] for key in candidate_parents}, local_bm25)
        for method in ("parent_full", "parent_balanced", "parent_lexical"):
            rankings[method] = traverse_children(parent_orders[method], child_orders)
        for method in METHODS:
            order = rankings[method]
            selected = [chunks[i] for i in order[:20]]
            packed = base.budget_pack([chunks[i] for i in order])
            packed_ids = [chunk.chunk_id for chunk in packed]
            for gold in primary[case_id]:
                article = article_key(gold.norm_id)
                article_rank = article_order.index(article) + 1
                parent = part_id(gold, units)
                local_rank = next((rank for rank, i in enumerate(child_orders.get(parent, []), 1)
                                   if base.is_match(gold, chunks[i], units)), None)
                reference = REF_PATTERN.search(gold.text) if len(gold.text) <= 240 else None
                referenced_article = f"art.{reference.group(1)}" if reference else None
                match_rank = next((rank for rank, chunk in enumerate(selected, 1)
                                   if base.is_match(gold, chunk, units)), None)
                hit = any(base.is_match(gold, chunk, units) for chunk in packed)
                row = {
                    "case_id": case_id, "case_group_id": cases_by_id[case_id]["case_group_id"],
                    "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                    "article_rank": article_rank, "variant": variant, "method": method,
                    "parent_rank": parent_orders.get(method, []).index(parent) + 1
                    if article_rank <= 10 and method != "flat_rrf" else None,
                    "local_child_rank": local_rank,
                    "referenced_article_rank": article_order.index(referenced_article) + 1
                    if referenced_article in article_order else None,
                    "top20_hit": match_rank is not None, "budget_hit": hit,
                    "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                    "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                    "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
                    "budget_chunk_ids": packed_ids,
                    "short_reference": reference is not None,
                }
                if method == "flat_rrf":
                    ref = baseline[(case_id, variant, gold.norm_id)]
                    if (row["top20_hit"] != ref["top_k_hit"]["20"] or hit != ref["budget_hit"]):
                        raise ValueError(f"flat baseline differs: {case_id}/{variant}/{gold.norm_id}")
                rows.append(row)
    expected = 164 * len(VARIANTS) * len(METHODS)
    if len(rows) != expected:
        raise ValueError(f"incomplete evaluation: {len(rows)} != {expected}")
    return {"meta": {"schema_version": 1, "split": "dev", "gold_version": "claim_specific_dev_v2",
                     "input_sha256": meta["input_sha256"], "audited_cases_sha256": meta["audited_cases_sha256"],
                     "v2_baseline_trace_sha256": base.sha256(v2.OUT),
                     "child_corpus_fingerprint": corpus_fingerprint(chunks),
                     "parent_corpus_fingerprint": corpus_fingerprint(parent_chunks),
                     "parent_count": len(parent_chunks), "parent_dense_truncated": parent_dense.truncated,
                     "query_variants": list(VARIANTS), "methods": list(METHODS),
                     "parent_rrf_k": 30, "child_rrf_k": base.RRF_K,
                     "budget_max_chunks": 20, "budget_tokens": 3000,
                     "model": DENSE_MODEL, "document_prefix": "", "query_prefix": DENSE_QUERY_PREFIX},
            "rows": rows}


def render_report(state: dict) -> str:
    rows, meta = state["rows"], state["meta"]
    groups = {(variant, method): [row for row in rows if row["variant"] == variant and row["method"] == method]
              for variant in VARIANTS for method in METHODS}
    if len(rows) != 164 * len(VARIANTS) * len(METHODS) or any(len(group) != 164 for group in groups.values()):
        raise ValueError("incomplete dev v2 hierarchy trace")
    baseline = {(row["case_id"], row["gold_norm_id"]): row
                for row in groups[("argument_claim", "flat_rrf")]}
    lines = ["# Поиск статья → часть → чанк · dev gold v2", "",
             "Проверен отдельный индекс частей: BM25 по всему тексту и dense по тексту части "
             "с лимитом модели 512 токенов, "
             "дополненные лучшим dense-сигналом дочернего чанка для длинных частей. "
             "Равновесный RRF ранжирует части; внутри каждой части локальный BM25+dense RRF ранжирует её чанки. "
             "Диагональный обход не отбрасывает части до отбора финального контекста. "
             "`parent_balanced` дополнительно чередует части по зафиксированному порядку десяти статей. "
             "`parent_lexical` исключает самостоятельный dense части для проверки его вклада.", "",
             "Основная когорта — 129 кейсов / 164 нормы уровня части или пункта. Статьи, запросы, m700 evidence, "
             "модель и диагностический бюджет 20 чанков / 3000 токенов те же, что в базовом опыте. "
             "Gold служит только оценке. Holdout, генератор и рабочий pipeline не затронуты.", "",
             "| Запрос | Метод | Норм @20 | Норм в бюджете | Все нормы кейса | Строгий ID | Покрытие текста |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        for method in METHODS:
            item = summary(groups[(variant, method)])
            lines.append(f"| `{variant}` | `{method}` | {item['top20']}/164 | {item['budget']}/164 | "
                         f"{item['all_cases']}/129 | {item['strict']}/164 | {item['mean_coverage']:.3f} |")
    lines.extend(["", "## Парная оценка на argument + claim", "",
                  "Разница — средняя доля найденных норм на кейс; 95% интервал получен bootstrap по группам кейсов.", "",
                  "| Метод | Вернулось / потерялось против flat RRF | Разница, 95% ДИ | Часть @20 среди кандидатов |",
                  "|---|---:|---:|---:|"])
    baseline_by_case = defaultdict(list)
    for row in baseline.values():
        baseline_by_case[row["case_id"]].append(row)
    case_ids = sorted(baseline_by_case)
    group_ids = [baseline_by_case[case_id][0]["case_group_id"] for case_id in case_ids]
    baseline_recall = [statistics.mean(row["budget_hit"] for row in baseline_by_case[case_id])
                       for case_id in case_ids]
    for method in METHODS[1:]:
        sample = groups[("argument_claim", method)]
        by_case = defaultdict(list)
        for row in sample:
            by_case[row["case_id"]].append(row)
        values = [statistics.mean(row["budget_hit"] for row in by_case[case_id]) for case_id in case_ids]
        ci = paired_group_bootstrap(baseline_recall, values, group_ids, samples=5000, seed=20261202)
        rescued = sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample)
        harmed = sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample)
        found = [row for row in sample if row["article_rank"] <= 10]
        parent20 = sum(row["parent_rank"] <= 20 for row in found)
        lines.append(f"| `{method}` | +{rescued} / −{harmed} | "
                     f"{ci.mean_delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}] | {parent20}/{len(found)} |")
    lines.extend(["", "## Части, пункты и короткие отсылки", "",
                  "Короткая отсылка: gold-норма до 240 символов с явным оборотом «в соответствии со статьей». "
                  "Попадание части по дочернему пункту считается отдельно от строгого ID и покрытия полного текста.", "",
                  "| Метод, argument + claim | Группа | В бюджете | Строгий ID | Покрытие текста |",
                  "|---|---|---:|---:|---:|"])
    for method in METHODS:
        sample = groups[("argument_claim", method)]
        for label, subset in (("части", [row for row in sample if row["gold_level"] == "part"]),
                              ("пункты", [row for row in sample if row["gold_level"] == "point"]),
                              ("короткие отсылки", [row for row in sample if row["short_reference"]])):
            if not subset:
                continue
            lines.append(f"| `{method}` | {label} | {sum(row['budget_hit'] for row in subset)}/{len(subset)} | "
                         f"{sum(row['strict_budget_hit'] for row in subset)}/{len(subset)} | "
                         f"{statistics.mean(row['coverage_budget'] for row in subset):.3f} |")
    lines.extend(["", "### Где теряется короткая отсылка", "",
                  "Все 32 метки этой группы — одна и та же норма, п. 1 ч. 2 ст. 42, "
                  "с отсылкой к ст. 33; это не 32 независимые правовые нормы. "
                  "Ранги части и пункта показаны при найденной gold-статье. "
                  "Пороговые срезы локализуют потери, но сами по себе не предсказывают итоговый бюджет.", "",
                  "| Метод | Статья @10 | Часть @20 среди кандидатов | Пункт @3 внутри части | Оба | В бюджете |",
                  "|---|---:|---:|---:|---:|---:|"])
    for method in METHODS[1:]:
        refs = [row for row in groups[("argument_claim", method)] if row["short_reference"]]
        found = [row for row in refs if row["article_rank"] <= 10]
        lines.append(f"| `{method}` | {len(found)}/{len(refs)} | "
                     f"{sum(row['parent_rank'] <= 20 for row in found)}/{len(found)} | "
                     f"{sum(row['local_child_rank'] is not None and row['local_child_rank'] <= 3 for row in found)}/{len(found)} | "
                     f"{sum(row['parent_rank'] <= 20 and row['local_child_rank'] is not None and row['local_child_rank'] <= 3 for row in found)}/{len(found)} | "
                     f"{sum(row['budget_hit'] for row in refs)}/{len(refs)} |")
    lines.extend(["", "Пример совместного эффекта: у `202600131210001056` gold-статья стоит третьей, "
                  "часть — восьмой, пункт — первым внутри неё, но общий top-20 его не содержит. "
                  "У `202600113223003846` та же короткая норма при рангах части 4 и пункта 1 "
                  "попала в бюджет. Ранг части и ранги дочерних чанков расходуют общие места совместно.", ""])
    lines.extend(["", "## Вывод", "",
                  "Отдельный parent index устраняет ограничение прежнего опыта: все части найденных статей "
                  "остаются кандидатами, а внутри части BM25 действительно пересчитывает IDF. "
                  "Полный BM25 + самостоятельный dense части ухудшил итоговую метрику до 44/164; "
                  "лексический маршрут с лучшим дочерним dense дал 66/164 против 61/164 у flat RRF. "
                  "Его парный доверительный интервал включает ноль, а нормы уровня части стали попадать "
                  "реже: 15/58 против 21/58. Короткая отсылка улучшилась с 3/32 до 7/32, но "
                  "при найденной статье и части ещё теряется на выборе пункта и в общем бюджете. "
                  "Подключать маршрут к рабочему pipeline пока рано: следующий эксперимент должен "
                  "сохранять цитату части и целево проверять короткий пункт без gold-подсказки. "
                  "Все выводы относятся к dev; holdout не служил для выбора метода.", "",
                  "## Воспроизведение", "", "```bash",
                  ".venv/bin/python scripts/eval_parent_child_hierarchy_dev_v2.py",
                  ".venv/bin/python scripts/eval_parent_child_hierarchy_dev_v2.py --report-only", "```", "",
                  "Детальные строки и ID контекста: gitignored `data/analysis/parent_child_hierarchy_dev_gold_v2.json`. "
                  f"Parent units: {meta['parent_count']}; превышают лимит 512 токенов при dense: "
                  f"{meta['parent_dense_truncated']}. Fingerprint parent-текстов: "
                  f"`{meta['parent_corpus_fingerprint']}`. SHA-256 входов:", ""])
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.extend([f"- `audited_cases`: `{meta['audited_cases_sha256']}`",
                  f"- `v2_baseline_trace`: `{meta['v2_baseline_trace_sha256']}`", ""])
    return "\n".join(lines)


def verify_saved_state(state: dict) -> None:
    """Report-only must not silently mix a stale trace with changed frozen inputs."""
    _, _, _, chunks, units, meta = v2.load_audited(input_args())
    parents, _, _, _ = parent_units(chunks, units)
    saved = state["meta"]
    expected = {
        "input_sha256": meta["input_sha256"],
        "audited_cases_sha256": meta["audited_cases_sha256"],
        "v2_baseline_trace_sha256": base.sha256(v2.OUT),
        "child_corpus_fingerprint": corpus_fingerprint(chunks),
        "parent_corpus_fingerprint": corpus_fingerprint(parents),
    }
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("saved hierarchy trace differs from current frozen inputs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    state = json.loads(TRACE.read_text(encoding="utf-8")) if args.report_only else evaluate()
    if args.report_only:
        verify_saved_state(state)
    if not args.report_only:
        TRACE.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(render_report(state), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
