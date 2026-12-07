#!/usr/bin/env python3
"""Re-evaluate exact-norm retrieval on current dev queries and audited gold.

Article rankings are the selected dev top-5/top-10 from the final article search.
The chunk BM25/dense/RRF method and 512-token chunk-query window remain the
historical diagnostic baseline. No holdout data enter this evaluation.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import statistics

from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as prior
from scripts import sync_exact_norm_inputs as sync
from scripts.validate_article_top5_selection_dev import bm25_restricted_selection
from scripts.replay_article_rrf import metrics as article_metrics
from index.bm25 import Bm25Index, load_chunks, tokenize
from index.dense import DenseIndex, SentenceTransformerEncoder, corpus_fingerprint, normalize
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key
from schemas.corpus import NormUnit

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
EDITION = ROOT / "data/law/2026-08-04"
CASES = ANALYSIS / "simple_scenario_dev_gold_current_v3.jsonl"
QUERIES = ANALYSIS / "article_condition_queries_dev_gold_current_v3.jsonl"
SOURCE_QUERIES = ANALYSIS / "article_condition_queries.jsonl"
FUSION = ANALYSIS / "article_verbatim_fusion_dev.json"
BM25_VIEWS = ANALYSIS / "article_bm25_query_views_dev.json"
RESERVE = ANALYSIS / "article_dense_reserve_dev.json"
CHUNKS = EDITION / "chunks_structural_m700_source_offsets.jsonl"
UNITS = EDITION / "norm_units.jsonl"
CACHE = ANALYSIS / "dense_exact_norm_m700"
OUT = ANALYSIS / "exact_norm_current_v3.jsonl"
META = ANALYSIS / "exact_norm_current_v3.meta.json"
REPORT = ROOT / "evals/reports/exact_norm_current_v3.md"
EXPECTED = {
    "cases": "37ffa6e0e5f7b517aa85bcafe393b0029dbf1d7639f8cd91e3e64b843b7e5377",
    "queries": "8ab8cdd09380f79c1e4db24eeccbd40896fb3351cb8abcef1760d28a75deb455",
    "source_queries": sync.QUERIES_SHA256,
    "article_fusion": "343d282aefb86a720f6509ae1ee7ed2ffece89b05aa61b543070c7f0f9d386f7",
    "article_bm25_views": "f519aa3227261dfdd65d74bd9d5ed4b77a7a2212201786c25156f253e0fbce4a",
    "article_dense_reserve": "1eea0b5329680267bebb3d66ec70034a30a9c77a51daf0769f628d95b8397e64",
    "chunks": "618464a36416938977a592cb4224755e0fc1742d4e98d25805425c6edeb17ec6",
    "units": sync.UNITS_SHA256,
}


def load_inputs() -> tuple[list[dict], dict[str, dict], dict[str, list[str]], list, dict, dict]:
    paths = {"cases": CASES, "queries": QUERIES, "source_queries": SOURCE_QUERIES,
             "article_fusion": FUSION, "article_bm25_views": BM25_VIEWS,
             "article_dense_reserve": RESERVE, "chunks": CHUNKS, "units": UNITS}
    actual = {name: base.sha256(path) for name, path in paths.items()}
    if actual != EXPECTED:
        raise ValueError(f"current evaluation input changed: {actual}")
    cases = {row["case_id"]: row for row in base.read_jsonl(CASES)}
    queries = sorted(base.read_jsonl(QUERIES), key=lambda row: row["case_id"])
    source_queries = {row["case_id"]: row for row in base.read_jsonl(SOURCE_QUERIES)
                      if row["split"] == "dev"}
    fusion = json.loads(FUSION.read_text(encoding="utf-8"))
    bm25_views = json.loads(BM25_VIEWS.read_text(encoding="utf-8"))
    reserve = json.loads(RESERVE.read_text(encoding="utf-8"))
    units_list = [NormUnit.model_validate(row) for row in base.read_jsonl(UNITS)]
    units = {unit.norm_id: unit for unit in units_list}
    chunks = load_chunks(CHUNKS)
    if (len(cases) != 137 or len(queries) != 137 or len(source_queries) != 139
            or len(fusion["cases"]) != 139 or len(bm25_views["rankings"]) != 139
            or len(reserve["rankings"]) != 139 or len(units) != len(units_list)
            or len(chunks) != 2102
            or {row["case_id"] for row in queries} != set(cases)
            or set(fusion["cases"]) != set(source_queries)
            or set(bm25_views["rankings"]) != set(source_queries)
            or set(reserve["rankings"]) != set(source_queries)
            or any(trace["queries_sha256"] != actual["source_queries"]
                   for trace in (fusion, bm25_views, reserve))
            or reserve["frozen_sha256"] != actual["article_fusion"]
            or reserve["bm25_views_sha256"] != actual["article_bm25_views"]):
        raise ValueError("current dev case/query/article ranking mismatch")
    rankings = {}
    for query in queries:
        case_id = query["case_id"]
        case = cases[case_id]
        source = source_queries[case_id]
        if (case["split"] != "dev" or query["split"] != "dev"
                or case["case_group_id"] != query["case_group_id"]
                or query["blind_query"] != source["blind_query"]
                or case["target"]["gold_articles"] != query["gold_articles"]):
            raise ValueError(f"case/query/article ranking mismatch: {case_id}")
        dense = fusion["cases"][case_id]["dense"]
        bm25 = bm25_views["rankings"][case_id]["full_bm25"]
        baseline = reserve["rankings"][case_id]["new_3_1_tail5"]
        ranking = bm25_restricted_selection(baseline, dense, bm25, cutoff=3, margin=0)[:10]
        if (len(ranking) != 10 or len(set(ranking)) != 10
                or len(dense) != 84 or len(bm25) != 84 or len(baseline) != 84
                or set(baseline[:10]) != set(ranking)):
            raise ValueError(f"invalid article top-10: {case_id}")
        rankings[case_id] = ranking
    all_summary = summarize_article_metrics(cases, rankings, units)
    if (all_summary["all_137"]["5"]["hit"] != 129
            or all_summary["all_137"]["10"]["hit"] != 135):
        raise ValueError("selected article ranking differs from published dev metrics")
    return queries, cases, rankings, chunks, units, actual


def summarize_article_metrics(cases: dict, rankings: dict, units: dict) -> dict:
    primary = {case_id: case for case_id, case in cases.items()
               if base.gold_cohort(base.resolved_gold_units(case, units)) == "all_specific"}
    if len(primary) != 129:
        raise ValueError(f"expected 129 all-specific cases, got {len(primary)}")
    summary = {}
    for name, cohort in (("primary_129", primary), ("all_137", cases)):
        summary[name] = {}
        for cutoff in (5, 10):
            values = [article_metrics(case["target"]["gold_articles"], rankings[case_id], cutoff)
                      for case_id, case in cohort.items()]
            summary[name][str(cutoff)] = {
                "cases": len(cohort),
                "hit": int(sum(value[0] for value in values)),
                "recall": statistics.mean(value[1] for value in values),
                "ndcg": statistics.mean(value[2] for value in values),
                "all_hit": int(sum(value[3] for value in values)),
            }
    return summary


def evaluate() -> tuple[dict, list[dict]]:
    queries, cases, rankings, chunks, units, hashes = load_inputs()
    by_article: dict[str, list[int]] = defaultdict(list)
    for index, chunk in enumerate(chunks):
        for article in {article_key(norm_id) for norm_id in chunk.norm_ids}:
            by_article[article].append(index)
    encoder = SentenceTransformerEncoder(str(ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.build(chunks, encoder, cache_dir=CACHE, model_name=DENSE_MODEL, max_chunk=700)
    bm25 = Bm25Index(chunks)
    paired = {row["case_id"]: base.paired_queries(row["blind_query"]) for row in queries}
    query_items = [(row["case_id"], variant, paired[row["case_id"]][variant])
                   for row in queries for variant in ("argument", "argument_claim")]
    query_vectors = normalize(encoder.encode([item[2] for item in query_items], prefix=DENSE_QUERY_PREFIX))
    token_lengths = [len(encoder.model.tokenizer(DENSE_QUERY_PREFIX + text,
                                                truncation=False)["input_ids"])
                     for _, _, text in query_items]
    rows = []
    excluded = []
    for (case_id, variant, query), vector in zip(query_items, query_vectors, strict=True):
        case = cases[case_id]
        ranking = rankings[case_id]
        gold_units = base.resolved_gold_units(case, units)
        cohort = base.gold_cohort(gold_units)
        if variant == "argument":
            excluded.extend({"case_id": case_id, "gold_norm_id": unit.norm_id}
                            for unit in gold_units if unit.level == "article")
        bm25_scores = bm25._bm25.get_scores(tokenize(query))
        dense_scores = dense._vectors @ vector
        article_sources = (("predicted_top5", ranking[:5]),
                           ("predicted_top10", ranking),
                           ("oracle_gold", sorted({article_key(unit.norm_id) for unit in gold_units})))
        for source, articles in article_sources:
            indices = sorted({index for article in articles for index in by_article.get(article, [])})
            bm25_rank = base.ranked_indices(bm25_scores, indices)
            dense_rank = base.ranked_indices(dense_scores, indices)
            methods = {"bm25": bm25_rank, "dense": dense_rank,
                       "rrf": base.fuse_indices(dense_rank, bm25_rank)}
            for method, ordered in methods.items():
                ranked_chunks = [chunks[index] for index in ordered]
                for unit in gold_units:
                    if unit.level == "article":
                        continue
                    article = article_key(unit.norm_id)
                    predicted_rank = ranking.index(article) + 1 if article in ranking else None
                    local_rank = articles.index(article) + 1 if article in articles else None
                    diagnostic = base.diagnose(
                        unit, local_rank, [chunks[index] for index in by_article.get(article, [])],
                        ranked_chunks, units, article_cutoff=len(articles))
                    rows.append({"case_id": case_id, "case_group_id": case["case_group_id"],
                                 "cohort": cohort, "gold_norm_id": unit.norm_id,
                                 "gold_level": unit.level, "gold_article": article,
                                 "query_variant": variant, "article_source": source,
                                 "method": method, "predicted_article_rank": predicted_rank,
                                 **diagnostic})
    article_summary = summarize_article_metrics(cases, rankings, units)
    meta = {"schema_version": 3, "split": "dev", "input_sha256": hashes,
            "model": DENSE_MODEL, "article_method": "reserve_dense_bm25_top3",
            "article_query_max_tokens": 8192, "chunk_query_max_tokens": 512,
            "chunk_query_truncated_count": sum(n > 512 for n in token_lengths),
            "chunk_query_count": len(token_lengths),
            "claim_not_seen_by_chunk_dense_cases": sum(n >= 512 for n in token_lengths[0::2]),
            "chunk_fingerprint": corpus_fingerprint(chunks),
            "dense_truncated_chunks": dense.truncated,
            "budget_tokens": base.TOKEN_BUDGET, "budget_max_chunks": base.MAX_CHUNKS,
            "article_metrics": article_summary, "excluded_article_gold": excluded}
    return meta, rows


def report(meta: dict, rows: list[dict]) -> str:
    lines = ["# Поиск точных норм на текущих dev-входах · v3", "",
             "137 dev-кейсов с исправленным gold, 129 кейсов и 164 нормы уровня части/пункта "
             "в основной метрике. Holdout не использован. Рейтинг статей из текущего "
             "зафиксированного итогового метода (RRF + резерв dense + BM25-правило top-5); "
             "поиск чанков — прежние BM25, dense и RRF с "
             "512-токенным окном запроса. Чанки m700 с исправленными координатами; "
             "текст и ID чанков не менялись.", "",
             "| Когорта для выбора статей | Hit@5 | Recall@5 | NDCG@5 | Hit@10 | Recall@10 | NDCG@10 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, label in (("primary_129", "129 кейсов основной метрики"),
                       ("all_137", "Все 137 dev-кейсов")):
        a5, a10 = meta["article_metrics"][key]["5"], meta["article_metrics"][key]["10"]
        n = a5["cases"]
        lines.append(f"| {label} | {a5['hit']}/{n} | {a5['recall']:.3f} | {a5['ndcg']:.3f} | "
                     f"{a10['hit']}/{n} | {a10['recall']:.3f} | {a10['ndcg']:.3f} |")
    lines += ["", "| Статьи | Запрос | Метод | Нормы @1 | @3 | @5 | @10 | @20 | Все нормы @20 | Бюджет: нормы | Бюджет: кейсы |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for source in ("predicted_top5", "predicted_top10", "oracle_gold"):
        for variant in ("argument", "argument_claim"):
            for method in ("bm25", "dense", "rrf"):
                agg = prior.aggregate(rows, source, variant, method)
                if agg["labels"] != 164 or agg["cases"] != 129:
                    raise ValueError("primary exact-gold cohort changed")
                cells = [f"{agg['cutoffs'][str(k)]['label_hit']}/164" for k in base.CUTOFFS]
                lines.append(f"| `{source}` | `{variant}` | `{method}` | " + " | ".join(cells) +
                             f" | {agg['cutoffs']['20']['case_all_hit']}/129 | "
                             f"{agg['budget']['label_hit']}/164 | {agg['budget']['case_all_hit']}/129 |")
    chosen = prior.aggregate(rows, "predicted_top10", "argument_claim", "rrf")
    paired = defaultdict(dict)
    for row in rows:
        if (row["cohort"] == "all_specific" and row["query_variant"] == "argument_claim"
                and row["method"] == "rrf" and row["article_source"] in {"predicted_top5", "predicted_top10"}):
            paired[(row["case_id"], row["gold_norm_id"])][row["article_source"]] = row["budget_hit"]
    gained = sum(values["predicted_top5"] and not values["predicted_top10"]
                 for values in paired.values())
    lost = sum(values["predicted_top10"] and not values["predicted_top5"]
               for values in paired.values())
    lines += ["", f"При ограничении пулом top-5 RRF получает {gained} норм и теряет {lost} "
              "относительно top-10 при том же бюджете. Это эффект конкуренции чанков "
              "между статьями, а не изменение gold."]
    lines += ["", "## Причины потери: top-10 статей, довод + claim, RRF", "",
              "| Причина | Норм |", "|---|---:|"]
    for key, label in (("no_structural_chunk", "Нет структурного чанка"),
                       ("article_top10_miss", "Статья вне top-10"),
                       ("chunk_top20_miss", "Чанк ниже top-20"),
                       ("budget_miss", "Чанк вне бюджета"),
                       ("found", "Норма в бюджете")):
        lines.append(f"| {label} | {chosen['losses'].get(key, 0)} |")
    lines += ["", f"Строгий ID @20: {chosen['cutoffs']['20']['strict_label_hit']}/164. "
              f"Среднее покрытие исходного текста в бюджете: {chosen['budget']['mean_span_coverage']:.3f}. "
              f"Из основной метрики исключено {len(meta['excluded_article_gold'])} меток уровня статьи.", "",
              f"Из {meta['chunk_query_count']} вариантов запроса {meta['chunk_query_truncated_count']} "
              "длиннее 512 токенов и обрезаются энкодером чанков. "
              f"В {meta['claim_not_seen_by_chunk_dense_cases']}/137 кейсах claim стоит после "
              "этой границы и не участвует в dense-поиске чанков. Результат нельзя "
              "приписывать одному лишь обновлению разметки: изменились также тексты входов, "
              "рейтинг статей и координаты покрытия; holdout не использован.", "",
              "## Воспроизведение", "", "```bash",
              ".venv/bin/python -m scripts.sync_exact_norm_inputs",
              ".venv/bin/python -m scripts.align_m700_source_offsets",
              ".venv/bin/python -m scripts.eval_exact_norm_current_v3", "```", "",
              "SHA-256 входов:", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- `trace`: `{meta['trace_sha256']}`", "",
              "Подробные покейсовые строки сохранены в gitignored "
              "`data/analysis/exact_norm_current_v3.jsonl`.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        _, cases, rankings, _, units, hashes = load_inputs()
        meta = json.loads(META.read_text(encoding="utf-8"))
        if meta["input_sha256"] != hashes or meta["trace_sha256"] != base.sha256(OUT):
            raise ValueError("saved exact-norm trace is stale")
        meta["article_metrics"] = summarize_article_metrics(cases, rankings, units)
        META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rows = base.read_jsonl(OUT)
    else:
        meta, rows = evaluate()
        OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                       encoding="utf-8")
        meta["trace_sha256"] = base.sha256(OUT)
        META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(meta, rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows; report: {REPORT}")


if __name__ == "__main__":
    main()
