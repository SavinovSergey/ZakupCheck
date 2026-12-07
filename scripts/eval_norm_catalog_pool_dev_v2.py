#!/usr/bin/env python3
"""Evaluate a broad norm-ID candidate pool from several source-grounded views.

This experiment does not select final evidence or change the production
retriever. Frozen article top-10 and query texts are reused. Gold labels are
read only to measure ranks after candidate lists have been constructed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import tokenize
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.norm_catalog import NormSearchView, build_catalog
from schemas.corpus import Chunk
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

ANALYSIS = hierarchy.ANALYSIS
CATALOG = ANALYSIS / "norm_catalog_dev_v2.json"
TRACE = ANALYSIS / "norm_catalog_pool_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/norm_catalog_pool_dev_gold_v2.md"
CUE_CACHE = ANALYSIS / "dense_norm_catalog_cue"
SOURCES = ("exact_bm25", "exact_dense", "cue_bm25", "cue_dense",
           "window1500_bm25", "window2500_bm25")
METHODS = (*SOURCES, "exact_union", "plus_cue", "plus_window1500",
           "plus_window2500", "plus_refs")
CUTOFFS = (20, 50, 100)


def index_views(views: list[NormSearchView]) -> BM25Okapi:
    return BM25Okapi([tokenize(view.text) or ["_empty"] for view in views])


def project(indices: list[int], views: list[NormSearchView], articles: set[str]) -> list[str]:
    result, seen = [], set()
    for i in indices:
        view = views[i]
        if "art." + view.article not in articles:
            continue
        for norm_id in view.norm_ids:
            if norm_id not in seen:
                result.append(norm_id)
                seen.add(norm_id)
    return result


def round_robin(orders: list[list[str]]) -> list[str]:
    if not orders:
        raise ValueError("missing candidate sources")
    result, seen = [], set()
    for depth in range(max(map(len, orders))):
        for order in orders:
            if depth < len(order) and order[depth] not in seen:
                result.append(order[depth])
                seen.add(order[depth])
    if any(set(order) != seen for order in orders):
        raise ValueError("candidate sources have different norm-ID universes")
    return result


def add_reverse_references(order: list[str], reverse: dict[str, list[str]],
                           candidate_ids: set[str]) -> list[str]:
    """One hop only: a match in a referred article can propose its referrer."""
    result, seen = [], set()
    for norm_id in order:
        for proposed in (norm_id, *reverse.get(norm_id.split(":ch.", 1)[0], [])):
            if proposed in candidate_ids and proposed not in seen:
                result.append(proposed)
                seen.add(proposed)
    if set(result) != candidate_ids:
        raise ValueError("reference expansion changed the candidate universe")
    return result


def match(gold, candidate_id: str, units: dict) -> bool:
    if candidate_id == gold.norm_id:
        return True
    return gold.level == "part" and units[candidate_id].parent_norm_id == gold.norm_id


def first_rank(gold, order: list[str], units: dict) -> int | None:
    return next((rank for rank, norm_id in enumerate(order, 1)
                 if match(gold, norm_id, units)), None)


def source_chunk_indices(exact: list[NormSearchView], chunks: list[Chunk], units: dict) -> list[list[int]]:
    by_id = defaultdict(list)
    by_part = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for norm_id in chunk.norm_ids:
            by_id[norm_id].append(i)
        by_part[hierarchy.parent_id(chunk, units)].append(i)
    result = []
    for view in exact:
        norm_id = view.norm_ids[0]
        unit = units[norm_id]
        indices = by_id[norm_id] if unit.level == "point" else by_part[norm_id]
        if not indices:
            raise ValueError(f"norm without m700 chunks: {norm_id}")
        result.append(indices)
    return result


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    prior = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if (prior["meta"]["input_sha256"] != meta["input_sha256"]
            or prior["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]):
        raise ValueError("frozen evidence trace differs")
    by_case = {case["case_id"]: case for case in cases}
    primary = {case_id: gold for case_id, case in by_case.items()
               if base.gold_cohort(gold := base.resolved_gold_units(case, units)) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev v2 cohort changed")
    catalog, references = build_catalog(units)
    CATALOG.write_text(json.dumps({"meta": {"norm_units_sha256": meta["input_sha256"]["norm_units"],
                                              "view_counts": {key: len(value) for key, value in catalog.items()},
                                              "reference_count": len(references)},
                                   "views": {key: [asdict(view) for view in value]
                                             for key, value in catalog.items()},
                                   "references": [asdict(ref) for ref in references]},
                                  ensure_ascii=False) + "\n", encoding="utf-8")
    bm25 = {kind: index_views(views) for kind, views in catalog.items()}
    encoder = SentenceTransformerEncoder(str(ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    m700 = DenseIndex.load_cached(chunks, encoder, cache_dir=ANALYSIS / "dense_exact_norm_m700",
                                  model_name=DENSE_MODEL, max_chunk=700)
    if m700 is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    cue_chunks = [Chunk(chunk_id=view.view_id, edition_id=next(iter(units.values())).edition_id,
                        chunking="window", text=view.text, char_start=0, char_end=0,
                        norm_ids=list(view.norm_ids)) for view in catalog["source_cue"]]
    cue_dense = DenseIndex.build(cue_chunks, encoder, cache_dir=CUE_CACHE,
                                  model_name=DENSE_MODEL, max_chunk=0)
    exact_sources = source_chunk_indices(catalog["exact"], chunks, units)
    reverse = defaultdict(list)
    for ref in references:
        if ref.source_norm_id not in reverse[ref.target_article_norm_id]:
            reverse[ref.target_article_norm_id].append(ref.source_norm_id)
    for values in reverse.values():
        values.sort(key=lambda norm_id: units[norm_id].order)
    query_by_id = {row["case_id"]: base.paired_queries(row["blind_query"])["argument_claim"]
                   for row in queries if row["case_id"] in primary}
    if set(query_by_id) != set(primary):
        raise ValueError("query IDs differ from primary cohort")
    case_ids = sorted(primary)
    vectors = normalize(encoder.encode([query_by_id[case_id] for case_id in case_ids],
                                       prefix=DENSE_QUERY_PREFIX))
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in prior["rows"]
                if row["variant"] == "argument_claim" and row["method"] == "combined"}
    if len(baseline) != 164:
        raise ValueError("combined baseline incomplete")
    rows, rankings = [], []
    for case_id, vector in zip(case_ids, vectors, strict=True):
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        articles = set(article_order[:10])
        candidate_ids = {view.norm_ids[0] for view in catalog["exact"]
                         if "art." + view.article in articles}
        if not candidate_ids:
            raise ValueError(f"empty article candidate pool: {case_id}")
        query_tokens = tokenize(query_by_id[case_id])
        source_orders = {}
        for kind, source_name in (("exact", "exact_bm25"), ("source_cue", "cue_bm25"),
                                  ("window_1500", "window1500_bm25"),
                                  ("window_2500", "window2500_bm25")):
            scores = bm25[kind].get_scores(query_tokens)
            ranked = base.ranked_indices(scores, list(range(len(catalog[kind]))))
            source_orders[source_name] = project(ranked, catalog[kind], articles)
            if set(source_orders[source_name]) != candidate_ids:
                raise ValueError(f"{source_name} misses norm IDs from chosen articles")
        m700_scores = m700._vectors @ vector
        exact_dense_scores = np.asarray([max(float(m700_scores[i]) for i in indices)
                                         for indices in exact_sources], dtype=np.float32)
        ranked = base.ranked_indices(exact_dense_scores, list(range(len(catalog["exact"]))))
        source_orders["exact_dense"] = project(ranked, catalog["exact"], articles)
        cue_scores = cue_dense._vectors @ vector
        ranked = base.ranked_indices(cue_scores, list(range(len(catalog["source_cue"]))))
        source_orders["cue_dense"] = project(ranked, catalog["source_cue"], articles)
        orders = dict(source_orders)
        orders["exact_union"] = round_robin([source_orders[name] for name in SOURCES[:2]])
        orders["plus_cue"] = round_robin([source_orders[name] for name in SOURCES[:4]])
        orders["plus_window1500"] = round_robin([source_orders[name] for name in SOURCES[:5]])
        orders["plus_window2500"] = round_robin([source_orders[name] for name in SOURCES])
        orders["plus_refs"] = add_reverse_references(orders["plus_window2500"], reverse, candidate_ids)
        if any(set(order) != candidate_ids or len(order) != len(candidate_ids)
               for order in orders.values()):
            raise ValueError(f"candidate universe mismatch: {case_id}")
        rankings.append({"case_id": case_id, "article_top10": article_order[:10],
                         "candidate_norm_count": len(candidate_ids),
                         "top100": {name: order[:100] for name, order in orders.items()}})
        for gold in primary[case_id]:
            article_rank = article_order.index(base.article_key(gold.norm_id)) + 1
            old = baseline[case_id, gold.norm_id]
            for name in METHODS:
                order = orders[name]
                rank = first_rank(gold, order, units)
                strict = order.index(gold.norm_id) + 1 if gold.norm_id in candidate_ids else None
                rows.append({"case_id": case_id, "case_group_id": by_case[case_id]["case_group_id"],
                             "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                             "article_rank": article_rank, "method": name,
                             "candidate_rank": rank, "strict_rank": strict,
                             "baseline_top20_hit": old["top20_hit"],
                             "baseline_budget_hit": old["budget_hit"]})
    if len(rows) != 164 * len(METHODS) or len(rankings) != 129:
        raise ValueError("incomplete norm catalog evaluation")
    return {"meta": {"schema_version": 1, "split": "dev", "gold_version": "claim_specific_dev_v2",
                     "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "catalog_sha256": base.sha256(CATALOG),
                     "cue_dense_cache": str(CUE_CACHE), "cue_dense_truncated": cue_dense.truncated,
                     "model": DENSE_MODEL, "query_variant": "argument_claim",
                     "methods": list(METHODS), "cutoffs": list(CUTOFFS)},
            "rows": rows, "rankings": rankings}


def report(state: dict) -> str:
    rows = state["rows"]
    by_method = {name: [row for row in rows if row["method"] == name] for name in METHODS}
    labels = by_method[METHODS[0]]
    article_found = [row for row in labels if row["article_rank"] <= 10]
    if len(article_found) != 149:
        raise ValueError(f"article ceiling changed: {len(article_found)}")
    by_case = defaultdict(list)
    for row in labels:
        by_case[row["case_id"]].append(row)
    case_ceiling = sum(all(row["article_rank"] <= 10 for row in group) for group in by_case.values())
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    window_ambiguity = {
        kind: sum(len(view["norm_ids"]) >= 3 for view in catalog["views"][kind])
        for kind in ("window_1500", "window_2500")
    }
    lines = ["# Каталог норм и широкий пул кандидатов · dev gold v2", "",
             "Это оценка **поиска кандидатов**, до выбора цитат и бюджета контекста. "
             "Top-10 статей и запрос `argument_claim` зафиксированы; gold не входит в каталог, "
             "индексы или ранжирование. Каждая часть и пункт имеют точный ID. "
             "Виды: исходный текст (`exact`), короткая извлечённая из источника карточка "
             "с заголовком и вводной частью (`source_cue`), перекрывающиеся окна части "
             "1500/2500 символов. Окно предлагает ID содержащей части и пересекающихся "
             "пунктов, но само не является точной цитатой. Для `exact_dense` переиспользованы "
             "m700 векторы; для `cue_dense` создан новый кеш. Окна оценены BM25: нынешний "
             "dense-энкодер ограничен 512 токенами и обрезал бы длинные окна.", "",
             f"Каталог: {catalog['meta']['view_counts']}; явных ссылок на другие статьи: "
             f"{catalog['meta']['reference_count']}. Кандидатов в top-10 статьях: "
             f"медиана {statistics.median(item['candidate_norm_count'] for item in state['rankings']):g}, "
             f"диапазон {min(item['candidate_norm_count'] for item in state['rankings'])}–"
             f"{max(item['candidate_norm_count'] for item in state['rankings'])}. "
             f"Потолок второго этапа по найденной статье: **149/164 норм**, "
             f"**{case_ceiling}/129 кейсов** со всеми нормами. Это не достижимый потолок "
             "по бюджетной цитате. Окна с несколькими пунктами: "
             f"{window_ambiguity['window_1500']}/{len(catalog['views']['window_1500'])} "
             "для 1500 символов и "
             f"{window_ambiguity['window_2500']}/{len(catalog['views']['window_2500'])} "
             "для 2500 символов.", "",
             "| Ранжирование ID | @20 из 149 | @50 из 149 | @100 из 149 | Строгий ID @100 | Все нормы кейса @100 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in METHODS:
        sample = by_method[name]
        hits = [sum(row["candidate_rank"] is not None and row["candidate_rank"] <= k
                    for row in sample) for k in CUTOFFS]
        strict = sum(row["strict_rank"] is not None and row["strict_rank"] <= 100 for row in sample)
        groups = defaultdict(list)
        for row in sample:
            groups[row["case_id"]].append(row)
        all_cases = sum(all(row["candidate_rank"] is not None and row["candidate_rank"] <= 100
                            for row in group) for group in groups.values())
        lines.append(f"| `{name}` | " + " | ".join(f"{count}/149" for count in hits)
                     + f" | {strict}/149 | {all_cases}/129 |")
    losses = [row for row in labels if row["article_rank"] <= 10 and not row["baseline_top20_hit"]]
    if len(losses) != 65:
        raise ValueError(f"baseline top20 losses changed: {len(losses)}")
    lines += ["", "## Для 65 исходных пропусков top-20", "",
              "| Метод | Пул @20 | @50 | @100 |", "|---|---:|---:|---:|"]
    for name in METHODS:
        lookup = {(row["case_id"], row["gold_norm_id"]): row for row in by_method[name]}
        sample = [lookup[row["case_id"], row["gold_norm_id"]] for row in losses]
        values = [sum(row["candidate_rank"] is not None and row["candidate_rank"] <= k
                      for row in sample) for k in CUTOFFS]
        lines.append(f"| `{name}` | " + " | ".join(f"{n}/65" for n in values) + " |")
    lookup = {name: {(row["case_id"], row["gold_norm_id"]): row for row in by_method[name]}
              for name in METHODS}
    def changes(method: str, baseline_method: str, cutoff: int) -> tuple[list[dict], list[dict]]:
        gained, lost = [], []
        for key, old in lookup[baseline_method].items():
            if old["article_rank"] > 10:
                continue
            new = lookup[method][key]
            before = old["candidate_rank"] is not None and old["candidate_rank"] <= cutoff
            after = new["candidate_rank"] is not None and new["candidate_rank"] <= cutoff
            if after and not before:
                gained.append(new)
            elif before and not after:
                lost.append(new)
        return gained, lost

    lines += ["", "## Парные изменения относительно `exact_dense`", "",
              "Положительный итог не означает улучшение финальных цитат: здесь ранжируются "
              "ID, а окна могут предложить сразу несколько соседних пунктов.", "",
              "| Метод | Добавлено @20 | Вытеснено @20 | Добавлено @100 | Вытеснено @100 |",
              "|---|---:|---:|---:|---:|"]
    for name in ("window1500_bm25", "plus_window1500", "plus_refs"):
        gain20, loss20 = changes(name, "exact_dense", 20)
        gain100, loss100 = changes(name, "exact_dense", 100)
        lines.append(f"| `{name}` | {len(gain20)} | {len(loss20)} | "
                     f"{len(gain100)} | {len(loss100)} |")
    graph_gain20, graph_loss20 = changes("plus_refs", "plus_window2500", 20)
    p1 = "44FZ:2026-08-04:art.42:ch.2:p.1"
    p1_gain20 = sum(row["gold_norm_id"] == p1 for row in graph_gain20)
    lines += ["", f"Собственно расширение по ссылкам добавило "
              f"{len(graph_gain20)} и вытеснило {len(graph_loss20)} норм в @20 "
              f"относительно `plus_window2500`; {p1_gain20} из добавленных "
              "относятся к п. 1 ч. 2 ст. 42. Эта норма явно ссылается на ст. 33. "
              "Поэтому результат сосредоточен на одном типе ошибок и требует отдельной "
              "проверки переноса на другие нормы."]
    case_ids = sorted(by_case)
    groups = [by_case[case_id][0]["case_group_id"] for case_id in case_ids]
    baseline_values = [statistics.mean(lookup["exact_dense"][case_id, row["gold_norm_id"]]["candidate_rank"] is not None
                                       and lookup["exact_dense"][case_id, row["gold_norm_id"]]["candidate_rank"] <= 100
                                       for row in by_case[case_id]) for case_id in case_ids]
    lines += ["", "## Парная оценка @100", "",
              "Разница доли найденных норм на кейс относительно `exact_dense`; "
              "bootstrap пересэмплирует группы закупок. Разница @100 не является "
              "выигрышем финального retrieval.", ""]
    for name in ("window1500_bm25", "plus_window1500", "plus_window2500", "plus_refs"):
        values = [statistics.mean(lookup[name][case_id, row["gold_norm_id"]]["candidate_rank"] is not None
                                  and lookup[name][case_id, row["gold_norm_id"]]["candidate_rank"] <= 100
                                  for row in by_case[case_id]) for case_id in case_ids]
        ci = paired_group_bootstrap(baseline_values, values, groups, samples=3000)
        lines.append(f"- `{name}`: Δ {ci.mean_delta:+.3f}, 95% ДИ [{ci.low:+.3f}, {ci.high:+.3f}].")
    lines += ["", "## Ограничения и следующий выбор", "",
              "`source_cue` — извлечение из исходного текста, а не сгенерированное описание "
              "правового смысла; отдельно и в смеси оно не улучшило @100 относительно "
              "сильного `exact_dense`. Окно может предложить несколько соседних пунктов; "
              "попадание ID в пул не означает, что локализатор различил их или что цитата "
              "уместится в 3000 токенов. Метрики пула ID не сопоставимы напрямую с прежними "
              "метриками top-20 чанков и бюджетного контекста. Следующий этап должен отдельно оценить точный "
              "выбор нормы из одинакового пула и сборку исходной цитаты. "
              "Holdout, генератор и рабочий pipeline не использовались.", "",
              "## Воспроизведение", "", "```bash",
              ".venv/bin/python scripts/eval_norm_catalog_pool_dev_v2.py",
              ".venv/bin/python scripts/eval_norm_catalog_pool_dev_v2.py --report-only",
              "```", "",
              "Подробные ID, ранги и поисковые виды хранятся в gitignored `data/analysis/`.", "",
              "SHA-256 входов:", ""]
    for key, digest in state["meta"]["input_sha256"].items():
        lines.append(f"- `{key}`: `{digest}`")
    lines += [f"- `audited_cases`: `{state['meta']['audited_cases_sha256']}`",
              f"- `combined_trace`: `{state['meta']['evidence_trace_sha256']}`",
              f"- `catalog`: `{state['meta']['catalog_sha256']}`",
              f"- `cue_dense_truncated`: {state['meta']['cue_dense_truncated']}", ""]
    return "\n".join(lines)


def verify_saved_state(state: dict) -> None:
    _, _, _, _, units, meta = v2.load_audited(hierarchy.input_args())
    catalog, references = build_catalog(units)
    saved = state["meta"]
    if (saved["input_sha256"] != meta["input_sha256"]
            or saved["audited_cases_sha256"] != meta["audited_cases_sha256"]
            or saved["evidence_trace_sha256"] != base.sha256(evidence.TRACE)
            or saved["catalog_sha256"] != base.sha256(CATALOG)
            or len(references) != json.loads(CATALOG.read_text(encoding="utf-8"))["meta"]["reference_count"]
            or {key: len(value) for key, value in catalog.items()}
            != json.loads(CATALOG.read_text(encoding="utf-8"))["meta"]["view_counts"]):
        raise ValueError("saved catalog trace differs from frozen inputs")


def main() -> None:
    report_only = "--report-only" in sys.argv[1:]
    if set(sys.argv[1:]) - {"--report-only"}:
        raise SystemExit("usage: eval_norm_catalog_pool_dev_v2.py [--report-only]")
    state = json.loads(TRACE.read_text(encoding="utf-8")) if report_only else evaluate()
    if report_only:
        verify_saved_state(state)
    else:
        TRACE.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(report(state), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
