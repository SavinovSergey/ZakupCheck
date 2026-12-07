#!/usr/bin/env python3
"""Relabel frozen dev retrieval rankings with claim-specific gold v2.

Saved top-20 and packed chunk IDs are the retrieval output. Only rankings for
the one case promoted from article-level to specific gold are recomputed where
older experiments did not save its rankings. No gold enters ranking.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, load_chunks, tokenize
from index.chunking_roles import covered_fraction
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_within_article_chunks as local
from scripts import eval_contextual_chunk_rerank as context
from scripts import eval_hierarchical_chunks_dev as hierarchy
from scripts import eval_chunk_size_dev as sizes

ANALYSIS = ROOT / "data/analysis"
TRACE = ANALYSIS / "retrieval_reevaluation_dev_gold_v2.jsonl"
REPORT = ROOT / "evals/reports/retrieval_reevaluation_dev_gold_v2.md"
SOURCES = {
    "quota": "article_chunk_quota_dev.jsonl",
    "merge": "dense_article_merge_dev.jsonl",
    "context": "contextual_chunk_rerank_k100_edge_dev.json",
    "deep_ce": "deep_article_ce_pool_dev.json",
    "size": "chunk_size_dev.json",
    "hierarchy": "hierarchical_chunks_dev.json",
    "local": "within_article_chunks_dev.jsonl",
}


def args_default() -> argparse.Namespace:
    return argparse.Namespace(
        queries=ANALYSIS / "article_condition_queries.jsonl",
        combined_cases=ANALYSIS / "simple_scenario_combined.jsonl",
        article_ranking=ANALYSIS / "article23_cards_dev.json",
        edition_dir=base.EDITION,
        audited_cases=v2.AUDITED_CASES,
        audited_meta=ANALYSIS / "simple_scenario_dev_gold_v2.meta.json",
        audit=v2.AUDIT,
    )


def read_source(name: str):
    path = ANALYSIS / SOURCES[name]
    if path.suffix == ".jsonl":
        return base.read_jsonl(path)
    return json.loads(path.read_text(encoding="utf-8"))


def config(name: str, row: dict) -> str:
    if name == "quota":
        return f"a{row['article_count']}_q{row['quota']}"
    if name in {"merge", "context", "deep_ce"}:
        return row["method"]
    if name == "size":
        return f"m{row['size']}_{row['variant']}_{row['method']}"
    if name == "hierarchy":
        return f"{row['variant']}_{row['method']}"
    raise ValueError(name)


def snapshots(rows: list[dict], name: str) -> dict[tuple[str, str], dict]:
    output = {}
    for row in rows:
        key = (row["case_id"], config(name, row))
        snap = {k: row[k] for k in ("selected_chunk_ids", "budget_chunk_ids")}
        if "backfill_chunk_ids" in row:
            snap["backfill_chunk_ids"] = row["backfill_chunk_ids"]
        previous = output.setdefault(key, snap)
        if previous != snap:
            raise ValueError(f"ranking varies by gold label: {name}/{key}")
    return output


def grouped_records(rows: list[dict], name: str) -> dict[tuple[str, str], list[dict]]:
    output = defaultdict(list)
    for row in rows:
        output[(row["case_id"], config(name, row))].append(row)
    return output


def recompute_promoted(case_id: str, queries: dict[str, dict], article_trace: dict,
                       corpora: dict[int, list], units: dict, encoder, dense_cache,
                       snap: dict[str, dict[tuple[str, str], dict]]) -> None:
    """Fill the sole newly primary case absent from v1 all-specific traces."""
    pair = base.paired_queries(queries[case_id]["blind_query"])
    vectors = normalize(encoder.encode([pair["argument"], pair["argument_claim"]], prefix=DENSE_QUERY_PREFIX))
    article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
    for size, chunks in corpora.items():
        by_article = defaultdict(list)
        for i, chunk in enumerate(chunks):
            by_article[article_key(chunk.norm_ids[0])].append(i)
        candidate = sorted(i for art in article_order[:10] for i in by_article.get(art, []))
        bm25 = Bm25Index(chunks)
        dense = dense_cache.get(size)
        for variant, vector in zip(("argument", "argument_claim"), vectors, strict=True):
            query = pair[variant]
            bm25_rank = base.ranked_indices(bm25._bm25.get_scores(tokenize(query)), candidate)
            methods = {"bm25": bm25_rank}
            if dense is not None:
                dense_rank = base.ranked_indices(dense._vectors @ vector, candidate)
                methods.update({"dense": dense_rank, "rrf": base.fuse_indices(dense_rank, bm25_rank)})
            for method, order in methods.items():
                ranked = [chunks[i] for i in order]
                packed = base.budget_pack(ranked)
                backfilled = sizes.backfill_pack(ranked)
                snap["size"][(case_id, f"m{size}_{variant}_{method}")] = {
                    "selected_chunk_ids": [chunk.chunk_id for chunk in ranked[:20]],
                    "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
                    "backfill_chunk_ids": [chunk.chunk_id for chunk in backfilled],
                }
            if size != 700:
                continue
            dense_rank = methods["dense"]
            bm25_rank = methods["bm25"]
            chunk_parents = [hierarchy.parent_id(chunk, units) for chunk in chunks]
            all_parents = sorted(set(chunk_parents), key=lambda p: units[p].order)
            parent_index = {parent: i for i, parent in enumerate(all_parents)}
            from rank_bm25 import BM25Okapi
            parent_bm25 = BM25Okapi([tokenize(units[p].text) or ["_empty"] for p in all_parents])
            parent_children = defaultdict(list)
            for i, parent in enumerate(chunk_parents):
                parent_children[parent].append(i)
            import numpy as np
            parent_vectors = normalize(np.stack([dense._vectors[parent_children[p]].mean(axis=0) for p in all_parents]))
            candidate_parents = {chunk_parents[i] for i in candidate}
            text_parents = hierarchy.fulltext_parent_order(
                parent_bm25.get_scores(tokenize(query)), parent_vectors @ vector,
                candidate_parents, parent_index)
            rankings = {"flat_rrf": base.fuse_indices(dense_rank, bm25_rank)}
            for cap in hierarchy.PARENT_CAPS:
                rankings[f"child_max_{cap}"] = hierarchy.hierarchical_order(
                    dense_rank, bm25_rank, chunk_parents, parent_cap=cap)[0]
                rankings[f"part_text_{cap}"] = hierarchy.hierarchical_order(
                    dense_rank, bm25_rank, chunk_parents, parent_cap=cap, parent_order=text_parents)[0]
            for method, order in rankings.items():
                ranked = [chunks[i] for i in order]
                snap["hierarchy"][(case_id, f"{variant}_{method}")] = {
                    "selected_chunk_ids": [chunk.chunk_id for chunk in ranked[:20]],
                    "budget_chunk_ids": [chunk.chunk_id for chunk in base.budget_pack(ranked)],
                }
            if variant == "argument_claim":
                contextual = context.contextual_chunks(chunks, units)
                raw_bm25 = bm25_rank
                context_bm25 = base.ranked_indices(Bm25Index(contextual)._bm25.get_scores(tokenize(query)), candidate)
                raw_order = base.fuse_indices(dense_rank, raw_bm25)
                context_order = base.fuse_indices(dense_rank, context_bm25)
                for method, order in (("raw_rrf", raw_order), ("context_rrf", context_order)):
                    ranked = [chunks[i] for i in order]
                    snap["context"][(case_id, method)] = {
                        "selected_chunk_ids": [chunk.chunk_id for chunk in ranked[:20]],
                        "budget_chunk_ids": [chunk.chunk_id for chunk in base.budget_pack(ranked)],
                    }


def recompute_local_missing(case_id: str, gold, variant: str, queries: dict[str, dict],
                            article_trace: dict, chunks: list, units: dict, encoder, dense,
                            local_bm25: dict, global_bm25, by_article: dict) -> dict[str, dict]:
    query = base.paired_queries(queries[case_id]["blind_query"])[variant]
    vector = normalize(encoder.encode([query], prefix=DENSE_QUERY_PREFIX))[0]
    dense_scores = dense._vectors @ vector
    global_scores = global_bm25._bm25.get_scores(tokenize(query))
    article = article_key(gold.norm_id)
    article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
    article_rank = article_order.index(article) + 1
    indices = by_article[article]
    filtered = None
    if article_rank <= 10:
        candidates = sorted(i for art in article_order[:10] for i in by_article.get(art, []))
        global_rrf = base.fuse_indices(
            base.ranked_indices(dense_scores, candidates), base.ranked_indices(global_scores, candidates))
        filtered = [i for i in global_rrf if i in set(indices)]
    ranks = local.local_rankings(query, dense_scores, indices, local_bm25[article], global_scores, filtered)
    return {method: local.diagnose_local(gold, order, chunks, units) for method, order in ranks.items()}


def main() -> None:
    args = args_default()
    queries_list, cases, article_trace, chunks700, units, meta = v2.load_audited(args)
    queries = {row["case_id"]: row for row in queries_list}
    case_by_id = {row["case_id"]: row for row in cases}
    gold_by_case = {case_id: base.resolved_gold_units(case, units) for case_id, case in case_by_id.items()}
    primary = {case_id: gold for case_id, gold in gold_by_case.items() if base.gold_cohort(gold) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited primary cohort changed")
    corpora = {size: load_chunks(base.EDITION / f"chunks_structural_m{size}.jsonl") for size in sizes.BM25_SIZES}
    ids_by_size = {size: {chunk.chunk_id: chunk for chunk in items} for size, items in corpora.items()}
    if len(ids_by_size[700]) != 2102:
        raise ValueError("m700 corpus changed")
    raw = {name: read_source(name) for name in SOURCES}
    records = {
        "quota": raw["quota"], "merge": raw["merge"],
        "context": raw["context"]["full_rows"] + [row for rows in raw["context"]["ce_rows"].values() for row in rows],
        "deep_ce": [row for item in raw["deep_ce"]["cases"].values() for row in item["rows"]],
        "size": raw["size"]["rows"], "hierarchy": raw["hierarchy"]["rows"],
    }
    snap = {name: snapshots(rows, name) for name, rows in records.items()}
    old_rows = {name: grouped_records(rows, name) for name, rows in records.items()}
    # The v1 all-specific experiments omitted one v2 case that previously had article-level gold.
    promoted = set(primary) - {case_id for case_id, _ in snap["size"]}
    if len(promoted) != 1 or promoted != set(primary) - {case_id for case_id, _ in snap["hierarchy"]}:
        raise ValueError(f"unexpected v2 cohort promotion: {promoted}")
    encoder = SentenceTransformerEncoder(str(ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    dense_cache = {}
    for size in sizes.DENSE_SIZES:
        dense_cache[size] = DenseIndex.load_cached(corpora[size], encoder,
            cache_dir=ANALYSIS / f"dense_exact_norm_m{size}", model_name=DENSE_MODEL, max_chunk=size)
        if dense_cache[size] is None:
            raise FileNotFoundError(f"dense m{size} cache missing")
    recompute_promoted(next(iter(promoted)), queries, article_trace, corpora, units, encoder, dense_cache, snap)
    probe_case = next(case_id for case_id in sorted(primary) if case_id != next(iter(promoted))
                      and (case_id, "raw_rrf") in snap["context"])
    probe = {name: {} for name in ("size", "hierarchy", "context")}
    recompute_promoted(probe_case, queries, article_trace, corpora, units, encoder, dense_cache, probe)
    for name in probe:
        for key, rebuilt in probe[name].items():
            if rebuilt != snap[name][key]:
                raise ValueError(f"frozen ranking reconstruction differs: {name}/{key}")
    # CE pilot pools and scores are frozen; each method's selected order is saved in its rows.
    local_rows = raw["local"]
    local_lookup = {(row["case_id"], row["query_variant"], row["method"], row["gold_norm_id"]): row
                    for row in local_rows}
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks700):
        by_article[article_key(chunk.norm_ids[0])].append(i)
    local_bm25 = {art: Bm25Index([chunks700[i] for i in indices]) for art, indices in by_article.items()}
    global_bm25 = Bm25Index(chunks700)
    local_missing = {}
    for case_id, golds in primary.items():
        for gold in golds:
            for variant in ("argument", "argument_claim"):
                if (case_id, variant, "rrf", gold.norm_id) not in local_lookup:
                    local_missing[(case_id, variant, gold.norm_id)] = recompute_local_missing(
                        case_id, gold, variant, queries, article_trace, chunks700, units, encoder,
                        dense_cache[700], local_bm25, global_bm25, by_article)
    out = []
    verified = defaultdict(int)
    for name in ("quota", "merge", "context", "deep_ce", "size", "hierarchy"):
        for (case_id, method), snapshot in snap[name].items():
            if case_id not in primary:
                continue
            size = int(method.split("_", 1)[0][1:]) if name == "size" else 700
            index = ids_by_size[size]
            selected = [index[i] for i in snapshot["selected_chunk_ids"]]
            packed = [index[i] for i in snapshot["budget_chunk_ids"]]
            backfill = [index[i] for i in snapshot.get("backfill_chunk_ids", [])]
            if not set(snapshot["budget_chunk_ids"]) <= set(snapshot["selected_chunk_ids"]):
                raise ValueError(f"budget outside top-20: {name}/{case_id}/{method}")
            article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
            for gold in primary[case_id]:
                article_rank = article_order.index(article_key(gold.norm_id)) + 1
                selected_hit = any(base.is_match(gold, chunk, units) for chunk in selected)
                budget_hit = any(base.is_match(gold, chunk, units) for chunk in packed)
                row = {"source": name, "config": method, "case_id": case_id,
                       "case_group_id": case_by_id[case_id]["case_group_id"], "gold_norm_id": gold.norm_id,
                       "gold_level": gold.level, "article_rank": article_rank,
                       "selected_hit": selected_hit, "budget_hit": budget_hit,
                       "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                       "span_coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end))}
                if name == "size":
                    row["backfill_budget_hit"] = any(base.is_match(gold, chunk, units) for chunk in backfill)
                out.append(row)
                original = old_rows[name].get((case_id, method), [])
                old = next((item for item in original if item["gold_norm_id"] == gold.norm_id), None)
                if old is not None:
                    if "selected_hit" in old and selected_hit != old["selected_hit"]:
                        raise ValueError(f"selected relabel mismatch: {name}/{case_id}/{method}/{gold.norm_id}")
                    if budget_hit != old["budget_hit"]:
                        raise ValueError(f"budget relabel mismatch: {name}/{case_id}/{method}/{gold.norm_id}")
                    verified[name] += 1
    for case_id, golds in primary.items():
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        for gold in golds:
            for variant in ("argument", "argument_claim"):
                computed = local_missing.get((case_id, variant, gold.norm_id))
                for method in local.METHODS:
                    old = local_lookup.get((case_id, variant, method, gold.norm_id))
                    result = old if old is not None else (computed or {}).get(method)
                    if result is None:
                        if method == "global_rrf_filtered" and article_order.index(article_key(gold.norm_id)) >= 10:
                            continue
                        raise ValueError(f"missing local rank: {case_id}/{gold.norm_id}/{variant}/{method}")
                    out.append({"source": "local", "config": f"{variant}_{method}", "case_id": case_id,
                                "case_group_id": case_by_id[case_id]["case_group_id"],
                                "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                                "article_rank": article_order.index(article_key(gold.norm_id)) + 1,
                                "local_rank": result["hierarchy_rank"],
                                "strict_local_rank": result["strict_id_rank"],
                                "span_coverage_20": result["span_coverage_20"]})
                    if old is not None:
                        verified["local"] += 1
    probe_gold = primary[probe_case][0]
    for variant in ("argument", "argument_claim"):
        rebuilt = recompute_local_missing(probe_case, probe_gold, variant, queries, article_trace,
                                          chunks700, units, encoder, dense_cache[700], local_bm25,
                                          global_bm25, by_article)
        for method, result in rebuilt.items():
            saved = local_lookup[(probe_case, variant, method, probe_gold.norm_id)]
            if (result["hierarchy_rank"], result["strict_id_rank"]) != (
                    saved["hierarchy_rank"], saved["strict_id_rank"]):
                raise ValueError(f"local ranking reconstruction differs: {probe_case}/{variant}/{method}")
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in out
                if row["source"] == "size" and row["config"] == "m700_argument_claim_rrf"}
    v2_trace = [row for row in base.read_jsonl(v2.OUT) if row["cohort"] == "all_specific"
                and row["article_source"] == "predicted_top10" and row["query_variant"] == "argument_claim"
                and row["method"] == "rrf"]
    if len(baseline) != 164 or len(v2_trace) != 164:
        raise ValueError("v2 baseline trace incomplete")
    for row in v2_trace:
        result = baseline[(row["case_id"], row["gold_norm_id"])]
        if (result["selected_hit"] != row["top_k_hit"]["20"] or result["budget_hit"] != row["budget_hit"]):
            raise ValueError(f"v2 baseline differs: {row['case_id']}/{row['gold_norm_id']}")
    TRACE.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out), encoding="utf-8")
    report = render_report(out, primary, verified, promoted, probe_case, meta)
    REPORT.write_text(report, encoding="utf-8")
    print(f"wrote {REPORT} ({len(out)} rows; {dict(verified)} existing labels checked)")


def render_report(rows: list[dict], primary: dict, verified: dict, promoted: set,
                  probe_case: str, meta: dict) -> str:
    by_config = defaultdict(list)
    for row in rows:
        by_config[(row["source"], row["config"])].append(row)
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in by_config[("size", "m700_argument_claim_rrf")]}

    def summary(source: str, config: str) -> tuple[int, int, int, int, int, int]:
        sample = by_config[(source, config)]
        cases = defaultdict(list)
        for row in sample:
            cases[row["case_id"]].append(row)
        budget = sum(row["budget_hit"] for row in sample)
        all_cases = sum(all(row["budget_hit"] for row in group) for group in cases.values())
        rescued = sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample)
        harmed = sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample)
        return len(sample), len(cases), budget, all_cases, rescued, harmed

    lines = ["# Переоценка retrieval-экспериментов · dev gold v2", "",
             "Сохранённые выдачи экспериментов повторно размечены по исправленному gold для выбранного довода. "
             "Основная когорта: 129 кейсов, 164 нормы уровня части/пункта. "
             "Рейтинг статей, запросы, редакция закона, модели и бюджет (20 чанков / 3000 токенов) фиксированы; holdout не использован. "
             "Новые ранжирования понадобились лишь для одного кейса, который в v1 не входил в основную когорту, "
             "и для новых меток в oracle-диагностике внутри статьи. CE-счета не пересчитывались: "
             "пилотные 30 кейсов зафиксированы по выборке v1, а не заново отобраны из v2.", "",
             "В таблицах `+/-` — нормы, возвращённые/потерянные относительно m700 RRF `argument_claim` "
             "на том же наборе кейсов. Пилот CE сравнивается только внутри фиксированных 30 кейсов.", ""]
    def table(title: str, source: str, configs: list[str], *, baseline_name: str | None = None):
        lines.extend([f"## {title}", "", "| Конфигурация | Нормы в бюджете | Все нормы кейса | + / − |",
                      "|---|---:|---:|---:|"])
        for conf in configs:
            n, cases, hit, all_cases, up, down = summary(source, conf)
            lines.append(f"| `{conf}` | {hit}/{n} | {all_cases}/{cases} | +{up} / −{down} |")
        lines.append("")
    table("Статьи и квоты", "quota", [f"a{a}_q{q}" for a in (3, 5, 10) for q in (0, 1, 2)])
    table("Dense и объединение внутри статей", "merge", ["global_rrf", "global_dense"] +
          [f"article_p{p}_d{d}" for p in (1, 2) for d in (10, 20, 40)])
    table("Контекстуализация и CE", "context", ["raw_rrf", "context_rrf", "ce_raw", "ce_context"])
    table("Глубокий CE-пул", "deep_ce", ["deep_ce_raw"])
    table("Размеры чанков: BM25", "size", [f"m{s}_argument_claim_bm25" for s in sizes.BM25_SIZES])
    table("Размеры чанков: dense и RRF", "size", [f"m{s}_argument_claim_{method}"
          for s in sizes.DENSE_SIZES for method in ("dense", "rrf")])
    table("Иерархический поиск", "hierarchy", ["argument_claim_flat_rrf"] +
          [f"argument_claim_{prefix}_{cap}" for prefix in ("child_max", "part_text") for cap in (3, 5, 10)])
    lines.extend(["## Вклад фрагмента извещения", "",
                  "Для каждого размера сравниваются те же нормы, статьи и метод. Значение — нормы в общем бюджете.", "",
                  "| Размер | Метод | Только довод | Довод + claim | Вернулось / потерялось |",
                  "|---|---|---:|---:|---:|"])
    for size in sizes.DENSE_SIZES:
        for method in ("bm25", "dense", "rrf"):
            old = {(row["case_id"], row["gold_norm_id"]): row for row in
                   by_config[("size", f"m{size}_argument_{method}")]}
            new = by_config[("size", f"m{size}_argument_claim_{method}")]
            old_hit = sum(row["budget_hit"] for row in old.values())
            new_hit = sum(row["budget_hit"] for row in new)
            up = sum(row["budget_hit"] and not old[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in new)
            down = sum(not row["budget_hit"] and old[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in new)
            lines.append(f"| `m{size}` | `{method}` | {old_hit}/164 | {new_hit}/164 | +{up} / −{down} |")
    lines.extend(["", "## Строгое совпадение и полнота текста", "",
                  "`Hit` допускает дочерний пункт вместо части. `Строгий ID` требует исходную норму; "
                  "покрытие — средняя доля её текстового интервала в диагностическом бюджете.", "",
                  "| Метод | Нормы в бюджете | Строгий ID | Покрытие текста | Части в бюджете | Пункты в бюджете |",
                  "|---|---:|---:|---:|---:|---:|"])
    for source, conf, label in (("size", "m700_argument_claim_rrf", "m700 RRF"),
                                ("size", "m500_argument_claim_dense", "m500 dense"),
                                ("size", "m1000_argument_claim_dense", "m1000 dense"),
                                ("hierarchy", "argument_claim_child_max_10", "child_max 10"),
                                ("hierarchy", "argument_claim_part_text_10", "part_text 10")):
        sample = by_config[(source, conf)]
        part = [row for row in sample if row["gold_level"] == "part"]
        point = [row for row in sample if row["gold_level"] == "point"]
        from statistics import mean
        lines.append(f"| {label} | {sum(row['budget_hit'] for row in sample)}/164 | "
                     f"{sum(row['strict_budget_hit'] for row in sample)}/164 | "
                     f"{mean(row['span_coverage_budget'] for row in sample):.3f} | "
                     f"{sum(row['budget_hit'] for row in part)}/{len(part)} | "
                     f"{sum(row['budget_hit'] for row in point)}/{len(point)} |")
    lines.extend(["", "Добор под 3000 токенов после первых 20 рангов возвращает "
                  f"{sum(row['backfill_budget_hit'] for row in by_config[('size', 'm700_argument_claim_rrf')])}/164 "
                  "норм для m700 RRF вместо 61/164 при прежней упаковке. Это отдельный вариант упаковки, "
                  "а не оценка нового ранжирования.", ""])
    lines.extend(["## Запрос и oracle-поиск внутри статьи", "",
                  "Локальная таблица показывает попадание в top-20 **внутри gold-статьи**, без общего бюджета десяти статей. "
                  "Gold выбирает статью только для этого диагностического контроля.", "",
                  "| Запрос | Метод | Нормы @20 | Все нормы @20 | Статья в top-10: нормы @20 |",
                  "|---|---|---:|---:|---:|"])
    for variant in ("argument", "argument_claim"):
        for method in local.METHODS:
            sample = by_config[("local", f"{variant}_{method}")]
            if not sample:
                continue
            hits = sum(row["local_rank"] is not None and row["local_rank"] <= 20 for row in sample)
            by_case = defaultdict(list)
            for row in sample:
                by_case[row["case_id"]].append(row)
            cases_all = sum(all(row["local_rank"] is not None and row["local_rank"] <= 20 for row in group)
                            for group in by_case.values())
            present = [row for row in sample if row["article_rank"] <= 10]
            present_hit = sum(row["local_rank"] is not None and row["local_rank"] <= 20 for row in present)
            lines.append(f"| `{variant}` | `{method}` | {hits}/{len(sample)} | {cases_all}/{len(by_case)} | "
                         f"{present_hit}/{len(present)} |")
    lines.extend(["", "## Проверка и интерпретация", "",
                  f"Повторно проверены {sum(value for name, value in verified.items() if name != 'local')} "
                  "неизменённых строк сохранённых результатов по попаданию в top-20 и бюджету; "
                  f"ещё {verified['local']} локальных строк использованы с прежними рангами. "
                  "m700 RRF на v2 также точно совпал по двум бинарным метрикам с независимым пересчётом "
                  "`exact_norm_funnel_dev_gold_v2.jsonl` для всех 164 норм. "
                  f"Дополнительно пересчитан кейс `{next(iter(promoted))}` для контекстного RRF, размеров и иерархии; "
                  f"тот же код восстановил сохранённые выдачи контрольного кейса `{probe_case}`.", "",
                  "Главная потеря остаётся после нахождения статьи: в базовом RRF 15/164 норм относятся "
                  "к статье вне top-10, 86/164 остаются ниже top-20 чанков, ещё 2/164 не помещаются "
                  "в бюджет. Локальный dense находит 128/149 норм в top-20 внутри уже найденной статьи, "
                  "но oracle-статья и отдельный локальный top-20 не дают такого же результата в общем контексте. "
                  "Увеличение чанка до m1000 с dense даёт +2 нормы к базовому RRF при 10 возвратах "
                  "и 8 потерях. Это слабый сигнал для дальнейшей проверки, а не повод менять pipeline. "
                  "Иерархия лучше поднимает отдельные пункты, но вытесняет части и снижает общий результат. "
                  "Наиболее простой следующий тест — добор пропущенных при упаковке чанков из рангов ниже 20 "
                  "с контролем полноты цитаты; эффект на этом dev уже виден как 69/164 вместо 61/164.", "",
                  "В старых отчётах знаменатель 173 относится к v1; их выводы следует читать через эту переоценку. "
                  "Точечная метрика здесь означает ID нормы или дочернего пункта для части; юридическая полнота цитаты "
                  "оценивается отдельно через строгий ID и покрытие текста. Отбор методов на dev предварителен.", "",
                  "## Воспроизведение", "", "```bash",
                  ".venv/bin/python scripts/build_argument_gold_dev_v2.py",
                  ".venv/bin/python scripts/eval_exact_norm_funnel_dev_v2.py --report-only",
                  ".venv/bin/python scripts/reevaluate_retrieval_dev_gold_v2.py", "```", "",
                  "Детальные строки сохранены в gitignored `data/analysis/retrieval_reevaluation_dev_gold_v2.jsonl`. "
                  "Входные trace в `data/analysis/` остаются прежними. "
                  f"Gold v2 SHA-256: `{meta['audited_cases_sha256']}`. "
                  f"Запросы SHA-256: `{meta['input_sha256']['queries']}`. "
                  f"Рейтинг статей SHA-256: `{meta['input_sha256']['article_ranking']}`. "
                  f"Корпус m700 SHA-256: `{meta['input_sha256']['chunks']}`.", "",
                  "SHA-256 сохранённых выдач:", ""])
    for name, path in SOURCES.items():
        lines.append(f"- `{path}`: `{base.sha256(ANALYSIS / path)}`")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
