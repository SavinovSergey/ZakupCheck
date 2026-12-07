#!/usr/bin/env python3
"""Count actual diagnostic context chunks after frozen dev exact-norm ranking.

Compares the flat RRF and the local BM25 norm-window selector followed by
global RRF, at top-5 and top-10 articles. Gold checks only verify the replay.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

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
from scripts import eval_norm_dense_bm25_stages_dev as stages  # noqa: E402
from scripts.run_frozen_article_rrf import dense_query_windows  # noqa: E402

TRACE = base.ANALYSIS / "exact_norm_context_budget_dev.jsonl"
META = base.ANALYSIS / "exact_norm_context_budget_dev.meta.json"
REPORT = ROOT / "evals/reports/exact_norm_context_budget_dev.md"
VARIANTS = (("all_chunks", "flat_rrf"), ("bm25", "local_bm25_global_rrf"))


def context_row(case_id: str, article_count: int, variant: str, ranked: list,
                gold_units: list[NormUnit], units: dict[str, NormUnit]) -> dict:
    top = ranked[:norm.MAX_CHUNKS]
    if len(top) != norm.MAX_CHUNKS:
        raise ValueError(f"fewer than 20 candidates: {case_id}, {article_count}, {variant}")
    packed = norm.budget_pack(ranked)
    costs = [max(1, math.ceil(len(chunk.text) / 3)) for chunk in top]
    packed_ids = {chunk.chunk_id for chunk in packed}
    skipped_ranks = [rank for rank, chunk in enumerate(top, 1) if chunk.chunk_id not in packed_ids]
    used = sum(costs[rank - 1] for rank, chunk in enumerate(top, 1)
               if chunk.chunk_id in packed_ids)
    if used > norm.TOKEN_BUDGET or len(packed) + len(skipped_ranks) != norm.MAX_CHUNKS:
        raise ValueError("context budget invariant failed")
    represented = {norm_id for chunk in packed for norm_id in chunk.norm_ids}
    articles = {article_key(norm_id) for norm_id in represented}
    return {"case_id": case_id, "article_count": article_count, "variant": variant,
            "candidate_chunks": len(ranked), "top20_chunks": len(top),
            "packed_chunks": len(packed), "skipped_top20_chunks": len(skipped_ranks),
            "first_skipped_rank": skipped_ranks[0] if skipped_ranks else None,
            "top20_token_cost": sum(costs), "packed_token_cost": used,
            "remaining_token_budget": norm.TOKEN_BUDGET - used,
            "represented_norm_ids": len(represented), "represented_articles": len(articles),
            "gold_norms": len(gold_units),
            "gold_in_top20": sum(any(norm.is_match(gold, chunk, units) for chunk in top)
                                 for gold in gold_units),
            "gold_in_budget": sum(any(norm.is_match(gold, chunk, units) for chunk in packed)
                                  for gold in gold_units),
            "top20_chunk_ids": [chunk.chunk_id for chunk in top],
            "packed_chunk_ids": [chunk.chunk_id for chunk in packed]}


def evaluate() -> tuple[dict, list[dict]]:
    queries = {row["case_id"]: row for row in norm.read_jsonl(base.QUERIES) if row["split"] == "dev"}
    cases = sorted(norm.read_jsonl(base.GOLD), key=lambda row: row["case_id"])
    if len(queries) != 139 or len(cases) != 137:
        raise ValueError("dev query or audited gold cohort changed")
    article_rankings = base.selected_rankings(cases)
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
    prior = {(row["case_id"], row["gold_norm_id"], row["article_count"],
              row["local_method"], row["global_method"]): row
             for row in norm.read_jsonl(stages.TRACE)}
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
            selected = article_rankings[case_id][:article_count]
            indices = sorted({i for article in selected for i in by_article.get(article, [])})
            rankings, _ = stages.stage_rankings(chunks, indices, selected, by_article,
                                                bm25_scores, dense_scores)
            for local_method, variant in VARIANTS:
                ranked = [chunks[i] for i in rankings[local_method, "rrf"]]
                row = context_row(case_id, article_count, variant, ranked, gold_units, units)
                for gold in gold_units:
                    old = prior[case_id, gold.norm_id, article_count, local_method, "rrf"]
                    in_top = any(norm.is_match(gold, chunk, units) for chunk in ranked[:20])
                    in_budget = any(norm.is_match(gold, chunk, units)
                                    for chunk in norm.budget_pack(ranked))
                    if in_top != old["top_k_hit"]["20"] or in_budget != old["budget_hit"]:
                        raise ValueError(f"saved stage result differs: {case_id}, {variant}")
                rows.append(row)
        print(f"evaluated {number}/{len(cohort_cases)}", flush=True)
    if len(rows) != 129 * len(base.ARTICLE_COUNTS) * len(VARIANTS):
        raise ValueError("missing budget rows")
    meta = {"split": "dev", "cases": 129, "norm_occurrences": 164,
            "query_windows": dict(sorted(windows.items())),
            "budget_chunks": norm.MAX_CHUNKS, "budget_tokens": norm.TOKEN_BUDGET,
            "token_cost": "max(1, ceil(len(chunk.text)/3))", "dense_model": DENSE_MODEL,
            "query_max_tokens": 8192,
            "input_sha256": {name: norm.sha256(path) for name, path in {
                "queries": base.QUERIES, "gold": base.GOLD, "article_fusion": base.FUSION,
                "article_bm25": base.BM25_ARTICLES, "article_reserve": base.RESERVE,
                "units": base.UNITS, "chunks": base.CHUNKS,
                "stages_trace": stages.TRACE,
            }.items()}}
    return meta, rows


def stats(rows: list[dict]) -> dict:
    if len(rows) != 129:
        raise ValueError("expected 129 cases per configuration")
    out = {}
    for key in ("candidate_chunks", "packed_chunks", "skipped_top20_chunks",
                "top20_token_cost", "packed_token_cost", "remaining_token_budget",
                "represented_norm_ids", "represented_articles"):
        values = sorted(row[key] for row in rows)
        out[key] = {"min": values[0], "mean": statistics.mean(values),
                    "median": statistics.median(values),
                    "p25": values[math.ceil(0.25 * len(values)) - 1],
                    "p75": values[math.ceil(0.75 * len(values)) - 1],
                    "p95": values[math.ceil(0.95 * len(values)) - 1],
                    "max": values[-1]}
    out["cases_with_token_skip"] = sum(row["skipped_top20_chunks"] > 0 for row in rows)
    out["cases_with_all_20"] = sum(row["packed_chunks"] == 20 for row in rows)
    out["gold_top20"] = sum(row["gold_in_top20"] for row in rows)
    out["gold_budget"] = sum(row["gold_in_budget"] for row in rows)
    out["gold_budget_losses"] = out["gold_top20"] - out["gold_budget"]
    out["packed_distribution"] = dict(sorted(Counter(row["packed_chunks"] for row in rows).items()))
    return out


def report(meta: dict, rows: list[dict]) -> str:
    summaries = {(count, variant): stats([row for row in rows
                                          if row["article_count"] == count and row["variant"] == variant])
                 for count in base.ARTICLE_COUNTS for _, variant in VARIANTS}
    stage_rows = norm.read_jsonl(stages.TRACE)
    stage_index = {(row["case_id"], row["gold_norm_id"], row["article_count"],
                    row["local_method"], row["global_method"]): row for row in stage_rows}
    lines = ["# Диагностический бюджет чанков норм · dev", "",
             "129 проверенных dev-кейсов, 164 gold-вхождения уровня части/пункта. "
             "Полный довод с проверенным claim, фиксированный рейтинг статей, "
             "корпус m700 и dense-кеш. Сравнены общий RRF и локальный BM25-выбор "
             "одного окна нормы с глобальным RRF при top-10 и top-5 статьях. "
             "Это диагностический retrieval-контекст, не фактический промпт генератора. "
             "Holdout и рабочий pipeline не затронуты.", "",
             "Сначала рассматриваются только первые 20 чанков ранжирования. "
             "Слева направо чанк добавляется, если его оценочная стоимость "
             "`max(1, ceil(len(text)/3))` не превышает остаток 3000. "
             "Непоместившийся чанк пропускается; чанки ниже ранга 20 "
             "для дозаполнения не рассматриваются. 3000 здесь — приближение по "
             "символам, не измерение токенизатором модели.", "",
             "## Сколько чанков доходит до диагностического контекста", "",
             "| Статей | Вариант | Кандидаты, медиана | В топе | В бюджете, медиана [p25–p75] | Среднее | p95 | Все 20, кейсов | Пропуски из-за 3000, кейсов |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for count in base.ARTICLE_COUNTS:
        for _, variant in VARIANTS:
            s = summaries[count, variant]
            p = s["packed_chunks"]
            lines.append(f"| {count} | {variant} | {s['candidate_chunks']['median']:.0f} | 20 | "
                         f"{p['median']:.0f} [{p['p25']:.0f}–{p['p75']:.0f}] | "
                         f"{p['mean']:.1f} | {p['p95']:.0f} | "
                         f"{s['cases_with_all_20']}/129 | {s['cases_with_token_skip']}/129 |")
    lines += ["", "| Статей | Вариант | Стоимость top-20, медиана | Использовано, медиана | Остаток, медиана | ID норм в контексте, медиана | Gold-нормы @20 → в бюджете |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for count in base.ARTICLE_COUNTS:
        for _, variant in VARIANTS:
            s = summaries[count, variant]
            lines.append(f"| {count} | {variant} | {s['top20_token_cost']['median']:.0f} | "
                         f"{s['packed_token_cost']['median']:.0f} | "
                         f"{s['remaining_token_budget']['median']:.0f} | "
                         f"{s['represented_norm_ids']['median']:.0f} | "
                         f"{s['gold_top20']}/164 → {s['gold_budget']}/164 "
                         f"(−{s['gold_budget_losses']}) |")
    lines += ["", "Медиана числа ID норм — число разных меток `norm_ids` в помещённых "
              "чанках, не число верных gold-норм. Один чанк может содержать "
              "несколько ID, а несколько чанков — один ID. В отчёте о качестве "
              "засчитываются только gold-нормы.", "",
              "## Полнота текста среди найденных норм", "",
              "| Статей | Вариант | Найдено gold-норм | Полное покрытие текста | Покрытие <50% | Медиана покрытия среди найденных |",
              "|---:|---|---:|---:|---:|---:|"]
    for count in base.ARTICLE_COUNTS:
        for local_method, variant in VARIANTS:
            hits = [row for row in stage_rows if row["article_count"] == count
                    and row["local_method"] == local_method and row["global_method"] == "rrf"
                    and row["budget_hit"]]
            coverage = [row["span_coverage_budget"] for row in hits]
            lines.append(f"| {count} | {variant} | {len(hits)}/164 | "
                         f"{sum(value >= 0.999999 for value in coverage)} | "
                         f"{sum(value < 0.5 for value in coverage)} | "
                         f"{statistics.median(coverage):.3f} |")
    lines.append("")
    for count in base.ARTICLE_COUNTS:
        gained = lost = 0
        for row in stage_rows:
            if (row["article_count"], row["local_method"], row["global_method"]) != (count, "bm25", "rrf"):
                continue
            old = stage_index[row["case_id"], row["gold_norm_id"], count, "all_chunks", "rrf"]
            new_full = row["budget_hit"] and row["span_coverage_budget"] >= 0.999999
            old_full = old["budget_hit"] and old["span_coverage_budget"] >= 0.999999
            gained += new_full and not old_full
            lost += old_full and not new_full
        lines.append(f"- Top-{count}: локальный выбор окна меняет полное покрытие "
                     f"gold-норм на +{gained}/−{lost} вхождений.")
    lines += ["", "Покрытие — доля символьного диапазона gold-нормы, закрытая "
              "объединением упакованных чанков. Иерархический hit может иметь "
              "низкое покрытие длинной части, если найден только короткий дочерний пункт. "
              "Для длинного пункта окно с правильным ID тоже может содержать лишь "
              "часть его текста.", "",
              "## Как засчитывается найденная gold-норма", "",
              "- Для gold-пункта требуется его точный `norm_id` в метаданных "
              "хотя бы одного чанка в top-20 или в упакованном контексте.",
              "- Для gold-части достаточно её собственного `norm_id` либо ID "
              "дочернего пункта в чанке. Это иерархическое попадание.",
              "- Дословное совпадение текста не требуется. Чанк-окно может "
              "содержать только фрагмент нормы, но при правильном ID получить hit.",
              "- Строгий ID считается отдельно, без дочернего пункта. Доля "
              "покрытия исходного текста считается по объединению координат "
              "попавших чанков на исходном тексте нормы; она не входит в условие hit.",
              "- Gold-разметка уровня статьи не входит в основные 129 кейсов "
              "и 164 вхождения.", "",
              "## Входы и воспроизведение", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- {name}: SHA-256 `{digest}`")
    lines += [f"- trace: SHA-256 `{meta['trace_sha256']}`",
              f"- model: `{meta['dense_model']}`; окно запроса {meta['query_max_tokens']}; "
              f"число окон: {meta['query_windows']}.", "",
              "Покейсовые списки чанков: gitignored `data/analysis/exact_norm_context_budget_dev.jsonl`. "
              "Повторить: `.venv/bin/python scripts/analyze_exact_norm_context_budget_dev.py`; "
              "пересобрать отчёт: добавить `--report-only`.", ""]
    return "\n".join(lines)


def main() -> None:
    report_only = sys.argv[1:] == ["--report-only"]
    if sys.argv[1:] and not report_only:
        raise SystemExit("usage: analyze_exact_norm_context_budget_dev.py [--report-only]")
    if report_only:
        meta = json.loads(META.read_text(encoding="utf-8"))
        expected = {name: norm.sha256(path) for name, path in {
            "queries": base.QUERIES, "gold": base.GOLD, "article_fusion": base.FUSION,
            "article_bm25": base.BM25_ARTICLES, "article_reserve": base.RESERVE,
            "units": base.UNITS, "chunks": base.CHUNKS,
            "stages_trace": stages.TRACE,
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
