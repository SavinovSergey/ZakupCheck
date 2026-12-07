#!/usr/bin/env python3
"""Dev-only two-stage selection of m700 norm candidates inside frozen articles.

Each norm ID nominates its best local chunk. The nominated chunks then compete
globally without an article quota. Gold is used only after ranking for evaluation.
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
from scripts.run_frozen_article_rrf import dense_query_windows  # noqa: E402

TRACE = base.ANALYSIS / "local_norm_candidates_dev.jsonl"
META = base.ANALYSIS / "local_norm_candidates_dev.meta.json"
REPORT = ROOT / "evals/reports/local_norm_candidates_dev.md"
VARIANTS = ("baseline", "dedup_global", "local_blend", "article_blend", "dense_local_blend")


def rank_values(ranking: list[int]) -> dict[int, float]:
    return {index: 1 / (norm.RRF_K + rank) for rank, index in enumerate(ranking, 1)}


def candidate_rankings(
    chunks: list, indices: list[int], articles: list[str], by_article: dict[str, list[int]],
    dense_scores: np.ndarray, bm25_scores: np.ndarray,
) -> tuple[dict[str, list[int]], dict]:
    global_dense = norm.ranked_indices(dense_scores, indices)
    global_bm25 = norm.ranked_indices(bm25_scores, indices)
    baseline = norm.fuse_indices(global_dense, global_bm25)
    global_dense_value = rank_values(global_dense)
    global_bm25_value = rank_values(global_bm25)
    global_value = {i: global_dense_value[i] + global_bm25_value[i] for i in indices}
    local_rrf_value: dict[int, float] = {}
    local_dense_value: dict[int, float] = {}
    article_value: dict[int, float] = {}
    norm_representative: dict[str, int] = {}
    local_norm_rank: dict[str, int] = {}
    selected_set = set(indices)
    for article_rank, article in enumerate(articles, 1):
        local_indices = [i for i in by_article.get(article, []) if i in selected_set]
        if not local_indices:
            continue
        local_dense = norm.ranked_indices(dense_scores, local_indices)
        local_bm25 = norm.ranked_indices(bm25_scores, local_indices)
        local_rrf = norm.fuse_indices(local_dense, local_bm25)
        dense_value = rank_values(local_dense)
        bm25_value = rank_values(local_bm25)
        for i in local_indices:
            local_rrf_value[i] = dense_value[i] + bm25_value[i]
            local_dense_value[i] = dense_value[i]
            article_value[i] = 1 / (norm.RRF_K + article_rank)
        # A long norm may have multiple windows. Keep its best locally ranked
        # window, but let a multi-norm window nominate each norm it covers.
        for local_rank, i in enumerate(local_rrf, 1):
            for norm_id in chunks[i].norm_ids:
                if article_key(norm_id) == article and norm_id not in norm_representative:
                    norm_representative[norm_id] = i
                    local_norm_rank[norm_id] = local_rank
    representatives = set(norm_representative.values())
    if not representatives <= selected_set or not representatives:
        raise ValueError("invalid local norm candidate pool")

    def sorted_by(score):
        return sorted(representatives, key=lambda i: (-score(i), i))

    rankings = {
        "baseline": baseline,
        "dedup_global": sorted_by(lambda i: global_value[i]),
        "local_blend": sorted_by(lambda i: global_value[i] + 0.5 * local_rrf_value[i]),
        "article_blend": sorted_by(lambda i: global_value[i] + 0.5 * local_rrf_value[i]
                                    + 0.25 * article_value[i]),
        "dense_local_blend": sorted_by(lambda i: global_value[i] + local_dense_value[i]),
    }
    return rankings, {"chunk_candidates": len(indices), "norm_candidates": len(norm_representative),
                      "representative_chunks": len(representatives), "local_norm_rank": local_norm_rank}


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
    prior = {(row["case_id"], row["gold_norm_id"], row["article_count"]): row
             for row in norm.read_jsonl(base.TRACE)
             if row["cohort"] == "all_specific" and row["method"] == "rrf"}
    rows = []
    windows = Counter()
    cohort_cases = [case for case in cases
                    if norm.gold_cohort(norm.resolved_gold_units(case, units)) == "all_specific"]
    if len(cohort_cases) != 129:
        raise ValueError("primary dev cohort changed")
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
            rankings, pool = candidate_rankings(chunks, indices, selected, by_article,
                                                 dense_scores, bm25_scores)
            for variant in VARIANTS:
                ranked = [chunks[i] for i in rankings[variant]]
                for gold in gold_units:
                    article = article_key(gold.norm_id)
                    article_rank = articles[case_id].index(article) + 1
                    diagnostic = norm.diagnose(gold, article_rank,
                                               [chunks[i] for i in by_article[article]], ranked, units)
                    strict_budget = any(gold.norm_id in chunk.norm_ids for chunk in norm.budget_pack(ranked))
                    if not diagnostic["available"]:
                        reason = "no_structural_chunk"
                    elif article_rank > article_count:
                        reason = "article_miss"
                    elif not diagnostic["top_k_hit"]["20"]:
                        reason = "chunk_top20_miss"
                    elif not diagnostic["budget_hit"]:
                        reason = "budget_miss"
                    else:
                        reason = "found"
                    rows.append({"case_id": case_id, "case_group_id": case["case_group_id"],
                                 "gold_norm_id": gold.norm_id, "gold_article": article,
                                 "article_rank": article_rank, "article_count": article_count,
                                 "variant": variant, "query_windows": len(query_windows),
                                 "chunk_candidates": pool["chunk_candidates"],
                                 "norm_candidates": pool["norm_candidates"],
                                 "representative_chunks": pool["representative_chunks"],
                                 "local_norm_rank": pool["local_norm_rank"].get(gold.norm_id),
                                 "strict_budget_hit": strict_budget, "first_loss": reason,
                                 **{key: value for key, value in diagnostic.items()
                                    if key != "first_loss"}})
                    if variant == "baseline":
                        old = prior[case_id, gold.norm_id, article_count]
                        if (diagnostic["hierarchy_rank"] != old["hierarchy_rank"] or
                                diagnostic["budget_hit"] != old["budget_hit"] or
                                diagnostic["strict_id_rank"] != old["strict_id_rank"]):
                            raise ValueError(f"baseline differs from saved trace: {case_id}, {gold.norm_id}")
        print(f"evaluated {number}/{len(cohort_cases)}", flush=True)
    if len(rows) != 164 * len(base.ARTICLE_COUNTS) * len(VARIANTS):
        raise ValueError("missing evaluation rows")
    meta = {"split": "dev", "cases": 129, "norm_occurrences": 164,
            "query_windows": dict(sorted(windows.items())),
            "variants": list(VARIANTS), "rrf_k": norm.RRF_K,
            "budget_chunks": norm.MAX_CHUNKS, "budget_tokens": norm.TOKEN_BUDGET,
            "dense_model": DENSE_MODEL, "query_max_tokens": 8192,
            "input_sha256": {name: norm.sha256(path) for name, path in {
                "queries": base.QUERIES, "gold": base.GOLD, "article_fusion": base.FUSION,
                "article_bm25": base.BM25_ARTICLES, "article_reserve": base.RESERVE,
                "units": base.UNITS, "chunks": base.CHUNKS, "baseline_trace": base.TRACE,
            }.items()}}
    return meta, rows


def summarize(rows: list[dict], count: int, variant: str) -> dict:
    sample = [row for row in rows if row["article_count"] == count and row["variant"] == variant]
    by_case = defaultdict(list)
    for row in sample:
        by_case[row["case_id"]].append(row)
    if len(sample) != 164 or len(by_case) != 129:
        raise ValueError("incomplete primary sample")
    return {"at20": sum(row["top_k_hit"]["20"] for row in sample),
            "case_at20": sum(all(row["top_k_hit"]["20"] for row in group) for group in by_case.values()),
            "budget": sum(row["budget_hit"] for row in sample),
            "case_budget": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
            "strict_budget": sum(row["strict_budget_hit"] for row in sample),
            "coverage": statistics.mean(row["span_coverage_budget"] for row in sample),
            "losses": Counter(row["first_loss"] for row in sample),
            "median_chunks": statistics.median(row["chunk_candidates"] for row in sample),
            "median_norms": statistics.median(row["norm_candidates"] for row in sample),
            "median_representatives": statistics.median(row["representative_chunks"] for row in sample)}


def report(meta: dict, rows: list[dict]) -> str:
    summaries = {(count, variant): summarize(rows, count, variant)
                 for count in base.ARTICLE_COUNTS for variant in VARIANTS}
    indexed = {(row["case_id"], row["gold_norm_id"], row["article_count"], row["variant"]): row
               for row in rows}
    lines = ["# Локальный отбор кандидатов норм · dev", "",
             "Эксперимент на 129 проверенных dev-кейсах, 164 gold-вхождениях уровня части/пункта. "
             "Рейтинг статей, полный довод с проверенным claim, корпус m700, dense-кеш и "
             "бюджет 20 чанков / 3000 токенов совпадают с "
             "`exact_norm_selected_articles_dev.md`. Holdout и рабочий pipeline не затронуты.", "",
             "Двухэтапный отбор: внутри каждой найденной статьи BM25 и dense ранжируют чанки "
             "по тем же глобально рассчитанным оценкам, "
             "их равновесный RRF выбирает лучшее окно для каждого `norm_id`. "
             "Объединённые представители ранжируются глобально без жёсткой квоты на статью. "
             "Варианты: baseline — общий RRF всех чанков; dedup_global — локальный выбор окна, "
             "затем общий RRF; local_blend — общий RRF + 0.5 локального RRF; "
             "article_blend — предыдущий балл + 0.25/(30+ранг статьи); "
             "dense_local_blend — общий RRF + локальный dense-балл. "
             "Все RRF-слагаемые имеют вид 1/(30+ранг).", "",
             "| Статей | Вариант | Норм @20 | Все нормы кейса @20 | Норм в бюджете | Все нормы кейса в бюджете | Строгий ID в бюджете | Покрытие текста |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for count in base.ARTICLE_COUNTS:
        for variant in VARIANTS:
            s = summaries[count, variant]
            lines.append(f"| {count} | {variant} | {s['at20']}/164 | {s['case_at20']}/129 | "
                         f"{s['budget']}/164 | {s['case_budget']}/129 | "
                         f"{s['strict_budget']}/164 | {s['coverage']:.3f} |")
    lines += ["", "## Парные изменения относительно общего RRF", "",
              "| Статей | Вариант | Добавлено норм в бюджете | Потеряно норм в бюджете |",
              "|---:|---|---:|---:|"]
    for count in base.ARTICLE_COUNTS:
        for variant in VARIANTS[1:]:
            sample = [row for row in rows if row["article_count"] == count and row["variant"] == variant]
            gained = sum(row["budget_hit"] and not indexed[row["case_id"], row["gold_norm_id"], count, "baseline"]["budget_hit"] for row in sample)
            lost = sum(not row["budget_hit"] and indexed[row["case_id"], row["gold_norm_id"], count, "baseline"]["budget_hit"] for row in sample)
            lines.append(f"| {count} | {variant} | {gained} | {lost} |")
    lines += ["", "## Диагностика", ""]
    for count in base.ARTICLE_COUNTS:
        s = summaries[count, "baseline"]
        lines.append(f"- Top-{count}: медиана {s['median_chunks']} чанков, "
                     f"{s['median_norms']} кандидатов-норм и "
                     f"{s['median_representatives']} уникальных чанков-представителей.")
    for count in base.ARTICLE_COUNTS:
        for variant in VARIANTS:
            losses = summaries[count, variant]["losses"]
            lines.append(f"- Top-{count} {variant}: статья вне набора {losses['article_miss']}, "
                         f"ниже top-20 {losses['chunk_top20_miss']}, "
                         f"не поместилась в бюджет {losses['budget_miss']}.")
    lines += ["", "## Ключевые нормы", "",
              "| Статей | Вариант | ст. 42 ч. 2 п. 1 | ст. 42 ч. 2 п. 4 | ст. 31 ч. 6 | ст. 7 ч. 3 |",
              "|---:|---|---:|---:|---:|---:|"]
    focus = ("art.42:ch.2:p.1", "art.42:ch.2:p.4", "art.31:ch.6", "art.7:ch.3")
    for count in base.ARTICLE_COUNTS:
        for variant in ("baseline", "dedup_global", "dense_local_blend"):
            sample = [row for row in rows if row["article_count"] == count and row["variant"] == variant]
            values = []
            for suffix in focus:
                subset = [row for row in sample if row["gold_norm_id"].endswith(suffix)]
                values.append(f"{sum(row['budget_hit'] for row in subset)}/{len(subset)}")
            lines.append(f"| {count} | {variant} | {' | '.join(values)} |")
    lines += ["", "Простой отбор одного окна каждой нормы при top-10 вернул 6 gold-вхождений "
              "(4 из ст. 42, 2 из ст. 31), при top-5 — 12 (10 из ст. 42, "
              "по одному из ст. 31 и 33). Ранее найденные нормы не потерялись. "
              "Локальный dense даёт более высокий счёт при top-5, но теряет 2 "
              "ранее найденных gold-вхождения. Короткий пункт ст. 42 ч. 2 п. 4 "
              "и часть 3 ст. 7 не улучшились ни в одном варианте.", "",
              "Это один опыт выбора метода на dev. Весовые варианты не следует "
              "переносить в рабочий pipeline до отдельной проверки качества цитат и ошибок."]
    lines += ["", "## Входы и воспроизведение", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- {name}: SHA-256 `{digest}`")
    lines += [f"- trace: SHA-256 `{meta['trace_sha256']}`",
              f"- model: `{meta['dense_model']}`; окно запроса {meta['query_max_tokens']}; "
              f"число окон: {meta['query_windows']}.", "",
              "Подробный trace сохранён в gitignored `data/analysis/local_norm_candidates_dev.jsonl`. "
              "Повторить: `.venv/bin/python scripts/eval_local_norm_candidates_dev.py`; "
              "пересобрать отчёт: добавить `--report-only`.", ""]
    return "\n".join(lines)


def main() -> None:
    report_only = sys.argv[1:] == ["--report-only"]
    if sys.argv[1:] and not report_only:
        raise SystemExit("usage: eval_local_norm_candidates_dev.py [--report-only]")
    if report_only:
        meta = json.loads(META.read_text(encoding="utf-8"))
        expected = {name: norm.sha256(path) for name, path in {
            "queries": base.QUERIES, "gold": base.GOLD, "article_fusion": base.FUSION,
            "article_bm25": base.BM25_ARTICLES, "article_reserve": base.RESERVE,
            "units": base.UNITS, "chunks": base.CHUNKS, "baseline_trace": base.TRACE,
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
