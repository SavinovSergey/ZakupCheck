#!/usr/bin/env python3
"""Isolate BM25 and dense contributions at both exact-norm retrieval stages.

Frozen dev article rankings and m700 chunks. Gold is evaluation-only. Within
each article, a local ranker picks one m700 window per norm ID; a global ranker
orders the resulting candidates without per-article quotas.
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
from scripts import eval_exact_norm_selected_articles_dev as base  # noqa: E402
from scripts import eval_local_norm_candidates_dev as previous  # noqa: E402
from scripts.run_frozen_article_rrf import dense_query_windows  # noqa: E402

METHODS = ("bm25", "dense", "rrf")
TRACE = base.ANALYSIS / "norm_dense_bm25_stages_dev.jsonl"
META = base.ANALYSIS / "norm_dense_bm25_stages_dev.meta.json"
REPORT = ROOT / "evals/reports/norm_dense_bm25_stages_dev.md"


def stage_rankings(chunks: list, indices: list[int], articles: list[str],
                   by_article: dict[str, list[int]], bm25_scores: np.ndarray,
                   dense_scores: np.ndarray) -> tuple[dict[tuple[str, str], list[int]], dict]:
    global_rank = {
        "bm25": norm.ranked_indices(bm25_scores, indices),
        "dense": norm.ranked_indices(dense_scores, indices),
    }
    global_rank["rrf"] = norm.fuse_indices(global_rank["dense"], global_rank["bm25"])
    ranked = {("all_chunks", method): order for method, order in global_rank.items()}
    representatives: dict[str, dict[str, int]] = {method: {} for method in METHODS}
    selected = set(indices)
    for article in articles:
        local_indices = [i for i in by_article.get(article, []) if i in selected]
        if not local_indices:
            continue
        local_rank = {
            "bm25": norm.ranked_indices(bm25_scores, local_indices),
            "dense": norm.ranked_indices(dense_scores, local_indices),
        }
        local_rank["rrf"] = norm.fuse_indices(local_rank["dense"], local_rank["bm25"])
        for method in METHODS:
            for i in local_rank[method]:
                for norm_id in chunks[i].norm_ids:
                    if article_key(norm_id) == article:
                        representatives[method].setdefault(norm_id, i)
    for local_method in METHODS:
        pool = set(representatives[local_method].values())
        if not pool or not pool <= selected:
            raise ValueError("invalid local norm candidate pool")
        for global_method in METHODS:
            ranked[local_method, global_method] = [i for i in global_rank[global_method] if i in pool]
    counts = {method: {"norm_ids": len(representatives[method]),
                       "representative_chunks": len(set(representatives[method].values()))}
              for method in METHODS}
    counts["all_chunks"] = {"representative_chunks": len(indices)}
    return ranked, counts


def evaluate() -> tuple[dict, list[dict]]:
    queries = {row["case_id"]: row for row in norm.read_jsonl(base.QUERIES) if row["split"] == "dev"}
    cases = sorted(norm.read_jsonl(base.GOLD), key=lambda row: row["case_id"])
    if len(queries) != 139 or len(cases) != 137:
        raise ValueError("dev query or audited gold cohort changed")
    articles = base.selected_rankings(cases)
    chunks = load_chunks(base.CHUNKS)
    unit_list = [NormUnit.model_validate(row) for row in norm.read_jsonl(base.UNITS)]
    units = {unit.norm_id: unit for unit in unit_list}
    if len(chunks) != 2102 or len(units) != len(unit_list):
        raise ValueError("m700 corpus changed")
    by_article: dict[str, list[int]] = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for article in {article_key(norm_id) for norm_id in chunk.norm_ids}:
            by_article[article].append(i)
    encoder = SentenceTransformerEncoder(str(base.MODEL), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=base.CACHE,
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None or dense.truncated:
        raise ValueError("verified m700 dense cache is missing or truncated")
    encoder.model.max_seq_length = 8192
    encoder.max_tokens = 8192
    tokenizer = encoder.model.tokenizer
    bm25 = Bm25Index(chunks)
    prior = {(row["case_id"], row["gold_norm_id"], row["article_count"], row["method"]): row
             for row in norm.read_jsonl(base.TRACE) if row["cohort"] == "all_specific"}
    prior_dedup = {(row["case_id"], row["gold_norm_id"], row["article_count"]): row
                   for row in norm.read_jsonl(previous.TRACE)
                   if row["variant"] == "dedup_global"}
    cohort_cases = [case for case in cases
                    if norm.gold_cohort(norm.resolved_gold_units(case, units)) == "all_specific"]
    if len(cohort_cases) != 129:
        raise ValueError("primary dev cohort changed")
    rows = []
    windows = Counter()
    for number, case in enumerate(cohort_cases, 1):
        case_id = case["case_id"]
        query = queries[case_id]["blind_query"]
        query_windows = dense_query_windows(query, tokenizer)
        windows[len(query_windows)] += 1
        vectors = normalize(encoder.encode(query_windows, prefix=DENSE_QUERY_PREFIX))
        dense_scores = (dense._vectors @ vectors.T).max(axis=1)
        bm25_scores = bm25._bm25.get_scores(tokenize(query))
        gold_units = norm.resolved_gold_units(case, units)
        for article_count in base.ARTICLE_COUNTS:
            selected = articles[case_id][:article_count]
            indices = sorted({i for article in selected for i in by_article.get(article, [])})
            rankings, pool_counts = stage_rankings(chunks, indices, selected, by_article,
                                                    bm25_scores, dense_scores)
            for (local_method, global_method), indices_ranked in rankings.items():
                ranked = [chunks[i] for i in indices_ranked]
                pack = norm.budget_pack(ranked)
                for gold in gold_units:
                    article = article_key(gold.norm_id)
                    article_rank = articles[case_id].index(article) + 1
                    diag = norm.diagnose(gold, article_rank,
                                         [chunks[i] for i in by_article[article]], ranked, units)
                    strict_budget = any(gold.norm_id in chunk.norm_ids for chunk in pack)
                    if not diag["available"]:
                        first_loss = "no_structural_chunk"
                    elif article_rank > article_count:
                        first_loss = "article_miss"
                    elif not diag["top_k_hit"]["20"]:
                        first_loss = "chunk_top20_miss"
                    elif not diag["budget_hit"]:
                        first_loss = "budget_miss"
                    else:
                        first_loss = "found"
                    row = {"case_id": case_id, "case_group_id": case["case_group_id"],
                           "gold_norm_id": gold.norm_id, "gold_article": article,
                           "article_count": article_count, "article_rank": article_rank,
                           "local_method": local_method, "global_method": global_method,
                           "norm_candidates": pool_counts[local_method].get("norm_ids"),
                           "representative_chunks": pool_counts[local_method]["representative_chunks"],
                           "query_windows": len(query_windows),
                           "strict_budget_hit": strict_budget, "first_loss": first_loss,
                           **{key: value for key, value in diag.items() if key != "first_loss"}}
                    rows.append(row)
                    if local_method == "all_chunks":
                        old = prior[case_id, gold.norm_id, article_count, global_method]
                        if (row["hierarchy_rank"] != old["hierarchy_rank"] or
                                row["budget_hit"] != old["budget_hit"] or
                                row["strict_id_rank"] != old["strict_id_rank"]):
                            raise ValueError(f"baseline differs: {case_id}, {global_method}")
                    elif (local_method, global_method) == ("rrf", "rrf"):
                        old = prior_dedup[case_id, gold.norm_id, article_count]
                        if (row["hierarchy_rank"] != old["hierarchy_rank"] or
                                row["budget_hit"] != old["budget_hit"] or
                                row["strict_id_rank"] != old["strict_id_rank"]):
                            raise ValueError(f"prior local result differs: {case_id}")
        print(f"evaluated {number}/{len(cohort_cases)}", flush=True)
    if len(rows) != 164 * len(base.ARTICLE_COUNTS) * (3 + 9):
        raise ValueError("missing evaluation rows")
    meta = {"split": "dev", "cases": 129, "norm_occurrences": 164,
            "query_windows": dict(sorted(windows.items())),
            "local_methods": list(METHODS), "global_methods": list(METHODS),
            "rrf_k": norm.RRF_K, "budget_chunks": norm.MAX_CHUNKS,
            "budget_tokens": norm.TOKEN_BUDGET, "dense_model": DENSE_MODEL,
            "query_max_tokens": 8192,
            "input_sha256": {name: norm.sha256(path) for name, path in {
                "queries": base.QUERIES, "gold": base.GOLD, "article_fusion": base.FUSION,
                "article_bm25": base.BM25_ARTICLES, "article_reserve": base.RESERVE,
                "units": base.UNITS, "chunks": base.CHUNKS,
                "baseline_trace": base.TRACE, "previous_local_trace": previous.TRACE,
            }.items()}}
    return meta, rows


def summarize(rows: list[dict], count: int, local: str, global_method: str) -> dict:
    sample = [row for row in rows if row["article_count"] == count
              and row["local_method"] == local and row["global_method"] == global_method]
    by_case = defaultdict(list)
    for row in sample:
        by_case[row["case_id"]].append(row)
    if len(sample) != 164 or len(by_case) != 129:
        raise ValueError("incomplete primary sample")
    return {"at20": sum(row["top_k_hit"]["20"] for row in sample),
            "budget": sum(row["budget_hit"] for row in sample),
            "cases_all": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
            "strict_budget": sum(row["strict_budget_hit"] for row in sample),
            "coverage": statistics.mean(row["span_coverage_budget"] for row in sample),
            "losses": Counter(row["first_loss"] for row in sample),
            "median_representatives": statistics.median(row["representative_chunks"] for row in sample)}


def report(meta: dict, rows: list[dict]) -> str:
    summary = {(count, local, global_method): summarize(rows, count, local, global_method)
               for count in base.ARTICLE_COUNTS for local in ("all_chunks", *METHODS)
               for global_method in METHODS if local != "all_chunks" or global_method in METHODS}
    lookup = {(row["case_id"], row["gold_norm_id"], row["article_count"],
               row["local_method"], row["global_method"]): row for row in rows}
    lines = ["# Вклад BM25 и dense в выбор точной нормы · dev", "",
             "129 проверенных dev-кейсов, 164 gold-вхождения уровня части/пункта. "
             "Рейтинг статей, полный довод с проверенным claim, корпус m700 и "
             "диагностический бюджет 20 чанков / 3000 токенов зафиксированы. "
             "Top-5 — префикс того же top-10. Holdout и рабочий pipeline не использованы.", "",
             "Локальная стадия выбирает одно лучшее окно для каждого `norm_id` внутри "
             "каждой найденной статьи. Глобальная стадия ранжирует выбранные окна "
             "между статьями без квоты на статью. BM25 использует IDF всего корпуса; "
             "локальность означает ограничение сравниваемых чанков статьёй. "
             "Dense использует тот же кеш, RRF — равные веса и k=30. "
             "Для чистого сравнения глобальный RRF рассчитан на всём пуле чанков, "
             "после чего отфильтрован до локальных кандидатов.", "",
             "## Попадание нормы в бюджет", "",
             "| Статей | Локальный выбор окна | Глобальное ранжирование | Нормы | Все нормы кейса | Строгий ID | Покрытие текста |",
             "|---:|---|---|---:|---:|---:|---:|"]
    for count in base.ARTICLE_COUNTS:
        for local in ("all_chunks", *METHODS):
            for global_method in METHODS:
                s = summary[count, local, global_method]
                lines.append(f"| {count} | {local} | {global_method} | "
                             f"{s['budget']}/164 | {s['cases_all']}/129 | "
                             f"{s['strict_budget']}/164 | {s['coverage']:.3f} |")
    lines += ["", "## Парные изменения к прежнему локальному RRF → глобальному RRF", "",
              "| Статей | Локальный выбор | Глобальный ранг | Добавлено норм | Потеряно норм |",
              "|---:|---|---|---:|---:|"]
    for count in base.ARTICLE_COUNTS:
        for local in METHODS:
            for global_method in METHODS:
                if (local, global_method) == ("rrf", "rrf"):
                    continue
                sample = [row for row in rows if row["article_count"] == count
                          and row["local_method"] == local and row["global_method"] == global_method]
                gained = sum(row["budget_hit"] and not lookup[row["case_id"], row["gold_norm_id"],
                                                           count, "rrf", "rrf"]["budget_hit"] for row in sample)
                lost = sum(not row["budget_hit"] and lookup[row["case_id"], row["gold_norm_id"],
                                                       count, "rrf", "rrf"]["budget_hit"] for row in sample)
                lines.append(f"| {count} | {local} | {global_method} | {gained} | {lost} |")
    lines += ["", "## Где методы дополняют друг друга", "",
              "При неизменном локальном выборе RRF пересечение попаданий двух "
              "глобальных ранжировщиков выглядит так:", "",
              "| Статей | Оба | Только BM25 | Только dense | Ни один | RRF теряет из объединения |",
              "|---:|---:|---:|---:|---:|---:|"]
    overlaps = {}
    for count in base.ARTICLE_COUNTS:
        overlap = Counter()
        for row in rows:
            if (row["article_count"], row["local_method"], row["global_method"]) != (count, "rrf", "rrf"):
                continue
            key = row["case_id"], row["gold_norm_id"], count, "rrf"
            lexical = lookup[key + ("bm25",)]["budget_hit"]
            semantic = lookup[key + ("dense",)]["budget_hit"]
            bucket = "both" if lexical and semantic else "bm25" if lexical else "dense" if semantic else "neither"
            overlap[bucket] += 1
            if (lexical or semantic) and not row["budget_hit"]:
                overlap["lost_union"] += 1
                overlap[f"lost_{bucket}"] += 1
        overlaps[count] = overlap
        lines.append(f"| {count} | {overlap['both']} | {overlap['bm25']} | "
                     f"{overlap['dense']} | {overlap['neither']} | {overlap['lost_union']} |")
    lines += ["", "Смена локального метода при фиксированном глобальном RRF меняет "
              "итог слабее, чем смена глобального метода. При top-5 локальные BM25, "
              "dense и RRF дают соответственно 83, 81 и 82 нормы в бюджете. "
              "При локальном RRF глобальные BM25, dense и RRF дают 66, 67 и 82. "
              "Локальный BM25 → глобальный RRF даёт +13/−0 к исходному общему RRF "
              "без отбора окон, но преимущество в 1–2 нормы перед другими локальными "
              "методами мало для вывода о лучшем селекторе.", "",
              "На коротком ст. 42 ч. 2 п. 1 при top-5 без локального отбора глобальный "
              "dense находит 19/32, BM25 — 0/32, RRF — 8/32. Значит лексический "
              "сигнал при равновесном смешивании вытесняет часть сильных dense-попаданий. "
              "Вне этого частого пункта при локальном RRF и top-5 BM25 находит "
              "66/132 вхождений, dense — 48/132. Вклад методов неоднороден по нормам; "
              "глобальный RRF даёт лучший суммарный результат, но не сохраняет "
              "все находки каждого метода. При top-5 из 17 вытесненных из "
              f"объединения вхождений {overlaps[5]['lost_dense']} находились только dense, "
              f"{overlaps[5]['lost_bm25']} — только BM25 и "
              f"{overlaps[5]['lost_both']} — обоими методами."]
    lines += ["", "## Диагностика по частым нормам", "",
              "| Статей | Локальный / глобальный | ст. 42 ч. 2 п. 1 | ст. 42 ч. 2 п. 4 | ст. 31 ч. 6 | ст. 7 ч. 3 |",
              "|---:|---|---:|---:|---:|---:|"]
    focus = ("art.42:ch.2:p.1", "art.42:ch.2:p.4", "art.31:ch.6", "art.7:ch.3")
    for count in base.ARTICLE_COUNTS:
        for local, global_method in (("all_chunks", "bm25"), ("all_chunks", "dense"),
                                     ("all_chunks", "rrf"), ("bm25", "bm25"),
                                     ("dense", "dense"), ("rrf", "rrf")):
            sample = [row for row in rows if row["article_count"] == count
                      and row["local_method"] == local and row["global_method"] == global_method]
            values = []
            for suffix in focus:
                subset = [row for row in sample if row["gold_norm_id"].endswith(suffix)]
                values.append(f"{sum(row['budget_hit'] for row in subset)}/{len(subset)}")
            lines.append(f"| {count} | {local} / {global_method} | {' | '.join(values)} |")
    lines += ["", "## Входы и воспроизведение", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- {name}: SHA-256 `{digest}`")
    lines += [f"- trace: SHA-256 `{meta['trace_sha256']}`",
              f"- model: `{meta['dense_model']}`; окно запроса {meta['query_max_tokens']}; "
              f"число окон: {meta['query_windows']}.", "",
              "Подробный trace: gitignored `data/analysis/norm_dense_bm25_stages_dev.jsonl`. "
              "Повторить: `.venv/bin/python scripts/eval_norm_dense_bm25_stages_dev.py`; "
              "пересобрать отчёт: добавить `--report-only`.", ""]
    return "\n".join(lines)


def main() -> None:
    report_only = sys.argv[1:] == ["--report-only"]
    if sys.argv[1:] and not report_only:
        raise SystemExit("usage: eval_norm_dense_bm25_stages_dev.py [--report-only]")
    if report_only:
        meta = json.loads(META.read_text(encoding="utf-8"))
        expected = {name: norm.sha256(path) for name, path in {
            "queries": base.QUERIES, "gold": base.GOLD, "article_fusion": base.FUSION,
            "article_bm25": base.BM25_ARTICLES, "article_reserve": base.RESERVE,
            "units": base.UNITS, "chunks": base.CHUNKS,
            "baseline_trace": base.TRACE, "previous_local_trace": previous.TRACE,
        }.items()}
        if meta["input_sha256"] != expected or meta["trace_sha256"] != norm.sha256(TRACE):
            raise ValueError("saved trace differs from current inputs")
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
