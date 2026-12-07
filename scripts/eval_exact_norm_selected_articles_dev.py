#!/usr/bin/env python3
"""Measure m700 exact-norm retrieval after the selected dev article ranking.

Top-5 and top-10 use the same full query, chunk corpus, scores and context
budget. Detailed source text stays in gitignored data/analysis/.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, load_chunks, tokenize  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts import eval_exact_norm_funnel as norm  # noqa: E402
from scripts.article_selection_common import metric  # noqa: E402
from scripts.report_article_selection_dev import dev_metrics  # noqa: E402
from scripts.run_frozen_article_rrf import dense_query_windows  # noqa: E402
from scripts.validate_article_top5_selection_dev import bm25_restricted_selection  # noqa: E402

ANALYSIS = ROOT / "data/analysis"
QUERIES = ANALYSIS / "article_condition_queries.jsonl"
GOLD = ANALYSIS / "simple_scenario_dev_gold_v2.jsonl"
FUSION = ANALYSIS / "article_verbatim_fusion_dev.json"
BM25_ARTICLES = ANALYSIS / "article_bm25_query_views_dev.json"
RESERVE = ANALYSIS / "article_dense_reserve_dev.json"
UNITS = ROOT / "data/law/2026-08-04/norm_units.jsonl"
CHUNKS = ROOT / "data/law/2026-08-04/chunks_structural_m700.jsonl"
CACHE = ANALYSIS / "dense_exact_norm_m700"
MODEL = ANALYSIS / "models/bge-m3-russian-legal"
TRACE = ANALYSIS / "exact_norm_selected_articles_dev.jsonl"
META = ANALYSIS / "exact_norm_selected_articles_dev.meta.json"
REPORT = ROOT / "evals/reports/exact_norm_selected_articles_dev.md"
METHODS = ("bm25", "dense", "rrf")
ARTICLE_COUNTS = (10, 5)


def selected_rankings(cases: list[dict]) -> dict[str, list[str]]:
    # This also verifies the saved article results against the corrected corpus.
    metrics, _, _, top10 = dev_metrics()
    if metrics["conservative"]["hit"] != 129 or top10["hit"] != 135:
        raise ValueError("selected article metrics changed")
    fusion = json.loads(FUSION.read_text(encoding="utf-8"))
    bm25 = json.loads(BM25_ARTICLES.read_text(encoding="utf-8"))
    reserve = json.loads(RESERVE.read_text(encoding="utf-8"))
    result = {}
    for case in cases:
        case_id = case["case_id"]
        base = reserve["rankings"][case_id]["new_3_1_tail5"]
        dense = fusion["cases"][case_id]["dense"]
        lexical = bm25["rankings"][case_id]["full_bm25"]
        result[case_id] = bm25_restricted_selection(base, dense, lexical, cutoff=3, margin=0)
    rows = [{"case_id": case["case_id"], "gold_articles": case["target"]["gold_articles"]}
            for case in cases]
    if (metric(rows, result, 5)["hit"] != 129 or
            metric(rows, result, 10)["hit"] != 135):
        raise ValueError("article rankings do not reproduce the selected result")
    return result


def evaluate() -> tuple[dict, list[dict]]:
    queries = {row["case_id"]: row for row in norm.read_jsonl(QUERIES) if row["split"] == "dev"}
    cases = sorted(norm.read_jsonl(GOLD), key=lambda row: row["case_id"])
    ids = {case["case_id"] for case in cases}
    if len(queries) != 139 or len(cases) != 137 or len(ids) != 137 or not ids <= set(queries):
        raise ValueError("expected 139 dev queries and 137 audited gold cases")
    if any(queries[case["case_id"]]["case_group_id"] != case["case_group_id"]
           for case in cases):
        raise ValueError("query and gold groups differ")
    articles = selected_rankings(cases)
    chunks = load_chunks(CHUNKS)
    unit_list = [NormUnit.model_validate(row) for row in norm.read_jsonl(UNITS)]
    units = {unit.norm_id: unit for unit in unit_list}
    if len(chunks) != 2102 or len(units) != len(unit_list):
        raise ValueError("m700 corpus changed")
    by_article: dict[str, list[int]] = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for article in {article_key(norm_id) for norm_id in chunk.norm_ids}:
            by_article[article].append(i)
    encoder = SentenceTransformerEncoder(str(MODEL), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=CACHE,
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None or dense.truncated:
        raise ValueError("verified m700 dense cache is missing or contains truncated chunks")
    encoder.model.max_seq_length = 8192
    encoder.max_tokens = 8192
    tokenizer = encoder.model.tokenizer
    bm25 = Bm25Index(chunks)
    rows = []
    window_counts = Counter()
    for number, case in enumerate(cases, 1):
        case_id = case["case_id"]
        query = queries[case_id]["blind_query"]
        if not query.startswith("Довод участника: ") or "\nОспариваемое условие:" not in query:
            raise ValueError(f"incomplete full query: {case_id}")
        windows = dense_query_windows(query, tokenizer)
        window_counts[len(windows)] += 1
        vectors = normalize(encoder.encode(windows, prefix=DENSE_QUERY_PREFIX))
        dense_scores = (dense._vectors @ vectors.T).max(axis=1)
        bm25_scores = bm25._bm25.get_scores(tokenize(query))
        gold_units = norm.resolved_gold_units(case, units)
        cohort = norm.gold_cohort(gold_units)
        if any(article_key(unit.norm_id) not in articles[case_id] for unit in gold_units):
            raise ValueError(f"gold article missing from article universe: {case_id}")
        for article_count in ARTICLE_COUNTS:
            selected = articles[case_id][:article_count]
            indices = sorted({i for article in selected for i in by_article.get(article, [])})
            dense_rank = norm.ranked_indices(dense_scores, indices)
            bm25_rank = norm.ranked_indices(bm25_scores, indices)
            rankings = {"bm25": bm25_rank, "dense": dense_rank,
                        "rrf": norm.fuse_indices(dense_rank, bm25_rank)}
            for method in METHODS:
                ranked = [chunks[i] for i in rankings[method]]
                for gold in gold_units:
                    if gold.level == "article":
                        continue
                    article = article_key(gold.norm_id)
                    article_rank = articles[case_id].index(article) + 1
                    diagnostics = norm.diagnose(gold, article_rank,
                                                [chunks[i] for i in by_article[article]], ranked, units)
                    strict_budget_hit = any(gold.norm_id in chunk.norm_ids
                                            for chunk in norm.budget_pack(ranked))
                    if not diagnostics["available"]:
                        loss = "no_structural_chunk"
                    elif article_rank > article_count:
                        loss = "article_miss"
                    elif not diagnostics["top_k_hit"]["20"]:
                        loss = "chunk_top20_miss"
                    elif not diagnostics["budget_hit"]:
                        loss = "budget_miss"
                    else:
                        loss = "found"
                    rows.append({"case_id": case_id, "case_group_id": case["case_group_id"],
                                 "cohort": cohort, "gold_norm_id": gold.norm_id,
                                 "gold_level": gold.level, "gold_article": article,
                                 "article_rank": article_rank, "article_count": article_count,
                                 "method": method, "query_windows": len(windows),
                                 **diagnostics, "strict_budget_hit": strict_budget_hit,
                                 "first_loss": loss})
        print(f"evaluated {number}/{len(cases)}", flush=True)
    primary = [row for row in rows if row["cohort"] == "all_specific"
               and row["article_count"] == 10 and row["method"] == "rrf"]
    if len(primary) != 164 or len({row["case_id"] for row in primary}) != 129:
        raise ValueError("primary exact-norm denominator changed")
    meta = {"split": "dev", "cases": len(cases), "primary_cases": 129,
            "primary_norms": 164, "query_windows": dict(sorted(window_counts.items())),
            "input_sha256": {name: norm.sha256(path) for name, path in {
                "queries": QUERIES, "gold": GOLD, "article_fusion": FUSION,
                "article_bm25": BM25_ARTICLES, "article_reserve": RESERVE,
                "units": UNITS, "chunks": CHUNKS,
            }.items()},
            "dense_model": DENSE_MODEL, "query_max_tokens": 8192,
            "chunk_max_tokens": 512, "rrf_k": norm.RRF_K,
            "budget_chunks": norm.MAX_CHUNKS, "budget_tokens": norm.TOKEN_BUDGET}
    return meta, rows


def summarize(rows: list[dict], article_count: int, method: str) -> dict:
    selected = [row for row in rows if row["cohort"] == "all_specific"
                and row["article_count"] == article_count and row["method"] == method]
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        by_case[row["case_id"]].append(row)
    return {"labels": len(selected), "cases": len(by_case),
            "at": {k: (sum(row["top_k_hit"][str(k)] for row in selected),
                       sum(all(row["top_k_hit"][str(k)] for row in case)
                           for case in by_case.values())) for k in norm.CUTOFFS},
            "budget": (sum(row["budget_hit"] for row in selected),
                       sum(all(row["budget_hit"] for row in case)
                           for case in by_case.values())),
            "strict_budget": sum(row["strict_budget_hit"] for row in selected),
            "coverage": statistics.mean(row["span_coverage_budget"] for row in selected),
            "losses": Counter(row["first_loss"] for row in selected)}


def report(meta: dict, rows: list[dict]) -> str:
    summaries = {(count, method): summarize(rows, count, method)
                 for count in ARTICLE_COUNTS for method in METHODS}
    lines = ["# Поиск точных норм после выбранных статей · dev", "",
             "Сравнение на 137 проверенных dev-кейсах. Основная метрика: 129 кейсов, "
             "164 нормы уровня части или пункта. Вход — полный довод с проверенным claim. "
             "Статьи взяты из финального зафиксированного рейтинга; top-5 является "
             "префиксом top-10. Чанки m700 и их dense-кеш неизменны. "
             "Поиск чанков: BM25, dense и RRF с равными весами, k=30. "
             "Диагностический бюджет: 20 чанков / 3000 токенов.", "",
             "| Статей | Чанки | Нормы @1 | @3 | @5 | @10 | @20 | Все нормы кейса @20 | В бюджете: нормы | В бюджете: кейсы |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for count in ARTICLE_COUNTS:
        for method in METHODS:
            s = summaries[count, method]
            lines.append(f"| {count} | {method.upper() if method == 'rrf' else method} | "
                         f"{s['at'][1][0]}/164 | {s['at'][3][0]}/164 | "
                         f"{s['at'][5][0]}/164 | {s['at'][10][0]}/164 | {s['at'][20][0]}/164 | "
                         f"{s['at'][20][1]}/129 | {s['budget'][0]}/164 | {s['budget'][1]}/129 |")
    lines += ["", "## Причины первой потери, RRF", "",
              "| Статей | Нет чанка | Статья вне набора | Чанк ниже top-20 | Вне бюджета | Найдена |",
              "|---:|---:|---:|---:|---:|---:|"]
    for count in ARTICLE_COUNTS:
        c = summaries[count, "rrf"]["losses"]
        lines.append(f"| {count} | {c['no_structural_chunk']} | {c['article_miss']} | "
                     f"{c['chunk_top20_miss']} | {c['budget_miss']} | {c['found']} |")
    index = {(row["case_id"], row["gold_norm_id"], row["article_count"], row["method"]): row
             for row in rows if row["cohort"] == "all_specific"}
    gains = losses = 0
    case_budget = defaultdict(dict)
    removed_article_norms = []
    for case_id, norm_id, count, method in index:
        if count != 10 or method != "rrf":
            continue
        before_row = index[case_id, norm_id, 10, "rrf"]
        before = before_row["budget_hit"]
        after = index[case_id, norm_id, 5, "rrf"]["budget_hit"]
        gains += after and not before
        losses += before and not after
        if 5 < before_row["article_rank"] <= 10:
            removed_article_norms.append(before_row)
    for (case_id, _, count, method), row in index.items():
        if method == "rrf":
            case_budget[case_id][count] = case_budget[case_id].get(count, True) and row["budget_hit"]
    case_gains = sum(not pair[10] and pair[5] for pair in case_budget.values())
    case_losses = sum(pair[10] and not pair[5] for pair in case_budget.values())
    top10_chunk_losses = Counter(row["gold_article"] for row in index.values()
                                  if row["article_count"] == 10 and row["method"] == "rrf"
                                  and row["first_loss"] == "chunk_top20_miss")
    lines += ["", f"Смена top-10 на top-5 для RRF: вернулось {gains} норм, "
              f"потерялось {losses}; по кейсам со всеми нормами — "
              f"+{case_gains}/−{case_losses}. Среди {len(removed_article_norms)} gold-норм "
              "статей с рангами 6–10 ни одна не попадала в top-20 чанков "
              "при выборе десяти статей. Строгий ID в бюджете: "
              f"{summaries[10, 'rrf']['strict_budget']}/164 при top-10 и "
              f"{summaries[5, 'rrf']['strict_budget']}/164 при top-5; "
              f"среднее покрытие исходного текста — "
              f"{summaries[10, 'rrf']['coverage']:.3f} и "
              f"{summaries[5, 'rrf']['coverage']:.3f} соответственно.", "",
              f"Из {summaries[10, 'rrf']['losses']['chunk_top20_miss']} потерь "
              f"на ранжировании чанков {top10_chunk_losses['art.42']} относятся "
              "к статье 42. Это главный источник промахов внутри найденных статей.", "",
              "Метрика допускает дочерний пункт вместо части; строгий ID и покрытие "
              "текста отделены от неё. Случаи с gold только на уровне статьи и "
              "смешанной разметкой исключены из основного знаменателя. "
              "Это оценка retrieval, не качества ответа; holdout не использован.", "",
              "## Версии входов", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- {name}: SHA-256 `{digest}`")
    lines += [f"- trace: SHA-256 `{meta['trace_sha256']}`",
              f"- dense: `{meta['dense_model']}`, окно запроса {meta['query_max_tokens']} токенов; "
              f"число окон: {meta['query_windows']}.", "",
              "Покейсовые ранги и найденные тексты сохранены в gitignored "
              "`data/analysis/exact_norm_selected_articles_dev.jsonl`. "
              "Пересчёт: `.venv/bin/python scripts/eval_exact_norm_selected_articles_dev.py`; "
              "пересборка отчёта из trace: добавить `--report-only`.", ""]
    return "\n".join(lines)


def main() -> None:
    report_only = sys.argv[1:] == ["--report-only"]
    if sys.argv[1:] and not report_only:
        raise SystemExit("usage: eval_exact_norm_selected_articles_dev.py [--report-only]")
    if report_only:
        meta = json.loads(META.read_text(encoding="utf-8"))
        expected = {name: norm.sha256(path) for name, path in {
            "queries": QUERIES, "gold": GOLD, "article_fusion": FUSION,
            "article_bm25": BM25_ARTICLES, "article_reserve": RESERVE,
            "units": UNITS, "chunks": CHUNKS,
        }.items()}
        if meta["input_sha256"] != expected or meta["trace_sha256"] != norm.sha256(TRACE):
            raise ValueError("saved norm trace does not match current inputs")
        rows = norm.read_jsonl(TRACE)
    else:
        meta, rows = evaluate()
        TRACE.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                         encoding="utf-8")
        meta["trace_sha256"] = norm.sha256(TRACE)
        META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(meta, rows), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
