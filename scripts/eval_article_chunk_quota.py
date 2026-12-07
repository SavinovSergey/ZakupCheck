#!/usr/bin/env python3
"""Dev-only test of fixed article prefixes and reserved chunk slots.

The article order, query, chunk scores and evidence budget are frozen. Only
the number of candidate articles and the minimum slots per article vary.
Case-level results stay under gitignored data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.chunking_roles import covered_fraction  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from schemas.corpus import Chunk, NormUnit  # noqa: E402
from scripts.eval_exact_norm_funnel import (  # noqa: E402
    ANALYSIS, EDITION, ARTICLE_METHOD, MAX_CHUNKS, STAGE, TOKEN_BUDGET,
    budget_pack, fuse_indices, gold_cohort, is_match, load_inputs,
    ranked_indices, read_jsonl, resolved_gold_units, sha256,
)

ARTICLE_COUNTS = (3, 5, 10)
QUOTAS = (0, 1, 2)
BASELINE = (10, 0)


def reserve_chunks(
    ranked: list[int],
    articles: list[str],
    chunk_articles: list[str],
    *,
    quota: int,
    limit: int = MAX_CHUNKS,
) -> list[int]:
    """Reserve per-article minimum in article order, then fill by global RRF.

    The best chunks of each article are its entries in the global RRF list;
    scores are not recomputed and no gold information enters selection.
    """
    if quota < 0 or limit < 0 or len(articles) != len(set(articles)):
        raise ValueError("invalid quota, limit or article list")
    if quota * len(articles) > limit:
        raise ValueError("reserved slots exceed total chunk limit")
    if any(chunk_articles[index] not in articles for index in ranked):
        raise ValueError("ranked chunk outside selected articles")
    if len(ranked) != len(set(ranked)):
        raise ValueError("duplicate chunk in ranking")
    if quota == 0:
        return ranked[:limit]
    selected: list[int] = []
    seen: set[int] = set()
    for article in articles:
        count = 0
        for index in ranked:
            if chunk_articles[index] == article:
                selected.append(index)
                seen.add(index)
                count += 1
                if count == quota:
                    break
    for index in ranked:
        if len(selected) == limit:
            break
        if index not in seen:
            selected.append(index)
            seen.add(index)
    return selected


def first_matching_rank(gold: NormUnit, ranked: list[Chunk], units: dict[str, NormUnit]) -> int | None:
    return next((rank for rank, chunk in enumerate(ranked, 1) if is_match(gold, chunk, units)), None)


def prior_baseline(path: Path) -> dict[tuple[str, str], dict]:
    selected = [row for row in read_jsonl(path)
                if row["query_variant"] == "argument_claim" and row["article_source"] == "predicted_top10"
                and row["method"] == "rrf"]
    lookup = {(row["case_id"], row["gold_norm_id"]): row for row in selected}
    if len(selected) != len(lookup) or len(lookup) != 178:
        raise ValueError("expected 178 exact-label rows in prior baseline")
    return lookup


def evaluate(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    queries, cases, article_trace, chunks, units, meta = load_inputs(args)
    prior = prior_baseline(args.prior_trace)
    meta["prior_trace_sha256"] = sha256(args.prior_trace)
    meta["article_counts"] = list(ARTICLE_COUNTS)
    meta["quotas"] = list(QUOTAS)
    meta["chunk_ranking"] = "RRF over BM25 and dense, recomputed within each article prefix"
    meta["quota_order"] = "article rank, then global RRF rank within article; fill by global RRF"
    meta["query_variant"] = "argument_claim"
    chunk_articles = [article_key(chunk.norm_ids[0]) for chunk in chunks]
    if any(any(article_key(norm_id) != chunk_articles[index] for norm_id in chunk.norm_ids)
           for index, chunk in enumerate(chunks)):
        raise ValueError("quota experiment requires single-article structural chunks")
    by_article: dict[str, list[int]] = defaultdict(list)
    for index, article in enumerate(chunk_articles):
        by_article[article].append(index)
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=args.cache_dir,
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("fresh exact-norm m700 dense cache is required; run eval_exact_norm_funnel.py")
    bm25 = Bm25Index(chunks)
    query_vectors = normalize(encoder.encode([row["blind_query"] for row in queries], prefix=DENSE_QUERY_PREFIX))
    cases_by_id = {case["case_id"]: case for case in cases}
    rows: list[dict] = []
    for query_row, vector in zip(queries, query_vectors, strict=True):
        case_id = query_row["case_id"]
        case = cases_by_id[case_id]
        gold_units = resolved_gold_units(case, units)
        cohort = gold_cohort(gold_units)
        ranking = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
        bm25_scores = bm25._bm25.get_scores(tokenize(query_row["blind_query"]))
        dense_scores = dense._vectors @ vector
        for article_count in ARTICLE_COUNTS:
            articles = ranking[:article_count]
            indices = sorted(index for article in articles for index in by_article.get(article, []))
            bm25_rank = ranked_indices(bm25_scores, indices)
            dense_rank = ranked_indices(dense_scores, indices)
            global_rank = fuse_indices(dense_rank, bm25_rank)
            if len(global_rank) != len(indices):
                raise ValueError("RRF dropped candidate chunks")
            for quota in QUOTAS:
                selected_indices = reserve_chunks(global_rank, articles, chunk_articles, quota=quota)
                selected = [chunks[index] for index in selected_indices]
                packed = budget_pack(selected)
                for gold in gold_units:
                    if gold.level == "article":
                        continue
                    article = article_key(gold.norm_id)
                    article_rank = ranking.index(article) + 1
                    local = [chunks[index] for index in global_rank if chunk_articles[index] == article]
                    local_rank = first_matching_rank(gold, local, units) if article_rank <= article_count else None
                    selected_rank = first_matching_rank(gold, selected, units)
                    budget_hit = first_matching_rank(gold, packed, units) is not None
                    if article_rank > article_count:
                        reason = "article_prefix_miss"
                    elif selected_rank is None:
                        reason = "chunk_selection_miss"
                    elif not budget_hit:
                        reason = "budget_miss"
                    else:
                        reason = "found"
                    rows.append({
                        "case_id": case_id, "case_group_id": case["case_group_id"], "cohort": cohort,
                        "gold_norm_id": gold.norm_id, "gold_article": article,
                        "article_rank": article_rank, "article_count": article_count, "quota": quota,
                        "global_rank": first_matching_rank(gold, [chunks[index] for index in global_rank], units),
                        "local_article_rank": local_rank,
                        "selected_rank": selected_rank, "selected_hit": selected_rank is not None,
                        "budget_hit": budget_hit, "first_loss": reason,
                        "span_coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                        "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
                        "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
                    })
    if len(rows) != 178 * len(ARTICLE_COUNTS) * len(QUOTAS):
        raise ValueError("exact-label or configuration count changed")
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in rows
                if (row["article_count"], row["quota"]) == BASELINE}
    if set(baseline) != set(prior):
        raise ValueError("baseline exact-label IDs differ")
    for key, row in baseline.items():
        expected = prior[key]
        if (row["selected_hit"] != expected["top_k_hit"]["20"]
                or row["budget_hit"] != expected["budget_hit"]
                or row["global_rank"] != expected["hierarchy_rank"]):
            raise ValueError(f"baseline result differs from exact-norm funnel: {key}")
    meta["cases"] = len(queries)
    meta["primary_cases"] = 130
    meta["primary_labels"] = 173
    return meta, rows


def summarize(rows: list[dict]) -> dict[tuple[int, int], dict]:
    primary = [row for row in rows if row["cohort"] == "all_specific"]
    by_config: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in primary:
        by_config[(row["article_count"], row["quota"])].append(row)
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in by_config[BASELINE]}
    output: dict[tuple[int, int], dict] = {}
    for config, sample in sorted(by_config.items()):
        if len(sample) != 173 or len({row["case_id"] for row in sample}) != 130:
            raise ValueError(f"incomplete primary cohort for {config}")
        by_case: dict[str, list[dict]] = defaultdict(list)
        for row in sample:
            by_case[row["case_id"]].append(row)
        output[config] = {
            "article_miss": sum(row["first_loss"] == "article_prefix_miss" for row in sample),
            "selected_labels": sum(row["selected_hit"] for row in sample),
            "selected_cases_all": sum(all(row["selected_hit"] for row in group) for group in by_case.values()),
            "budget_labels": sum(row["budget_hit"] for row in sample),
            "budget_cases_all": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
            "rescued_labels": sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample),
            "harmed_labels": sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample),
            "losses": dict(Counter(row["first_loss"] for row in sample)),
        }
    if set(output) != {(n, q) for n in ARTICLE_COUNTS for q in QUOTAS}:
        raise ValueError("missing candidate configuration")
    return output


def render_report(meta: dict, rows: list[dict], prior: dict[tuple[str, str], dict]) -> str:
    data = summarize(rows)
    base = data[BASELINE]
    primary = [row for row in rows if row["cohort"] == "all_specific"]
    baseline_rows = [row for row in primary if (row["article_count"], row["quota"]) == BASELINE]
    recoverable = [row for row in baseline_rows
                   if prior[(row["case_id"], row["gold_norm_id"])]["first_loss"] == "chunk_top20_miss"
                   and prior[(row["case_id"], row["gold_norm_id"])]["article_rank"] <= 10]
    if len(recoverable) != 92:
        raise ValueError("expected 92 chunk top-20 misses from the frozen baseline")
    local_buckets = Counter(
        "1" if row["local_article_rank"] == 1 else
        "2" if row["local_article_rank"] == 2 else
        "3-5" if row["local_article_rank"] is not None and row["local_article_rank"] <= 5 else
        ">5 or unavailable" for row in recoverable
    )
    q1, q2 = data[(10, 1)], data[(10, 2)]
    no_better = all(item["budget_labels"] <= base["budget_labels"]
                    and item["budget_cases_all"] <= base["budget_cases_all"]
                    for item in data.values())
    lines = ["# Отбор статей и квоты чанков · dev", "",
             "Проверка на тех же 139 dev-кейсах, зафиксированном порядке статей и `m700`-чанках. "
             "Основная метрика: 130 полностью размеченных до части/пункта кейсов, 173 gold-вхождения. "
             "Holdout не использован; статья не переранжируется.", "",
             "Варианты берут первые 3, 5 или 10 статей. Квота 0 — общий RRF top-20; "
             "квота 1/2 сначала резервирует столько лучших по RRF чанков каждой статьи "
             "в исходном порядке статей, затем заполняет свободные места общим RRF. "
             "Бюджет во всех вариантах — не более 20 чанков и 3000 токенов "
             "по `ceil(chars/3)`. Запрос всегда `argument_claim`; BM25, dense и RRF k=30 без настройки.", "",
             "| Статей | Резерв/статью | Пропущено на статьях | Норм @20 | Все нормы @20 | Норм в бюджете | Все нормы в бюджете | Восстановлено / потеряно к baseline |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for config in sorted(data):
        n, quota = config
        item = data[config]
        lines.append(f"| {n} | {quota} | {item['article_miss']}/173 | {item['selected_labels']}/173 | "
                     f"{item['selected_cases_all']}/130 | {item['budget_labels']}/173 | "
                     f"{item['budget_cases_all']}/130 | +{item['rescued_labels']} / -{item['harmed_labels']} |")
    lines += ["", f"Исходный вариант — 10 статей, квота 0: {base['selected_labels']}/173 норм @20, "
              f"{base['budget_labels']}/173 в бюджете, {base['budget_cases_all']}/130 кейсов со всеми нормами. "
              "Все его покейсовые попадания и ранги сверены с предыдущим trace.", "",
              "## Локальный ранг gold-чанка", "",
              "У 92 норм, находившихся ниже общего top-20 при наличии нужной статьи в top-10, "
              "лучший подходящий чанк внутри своей статьи имеет ранг:", "",
              "| Локальный ранг | Норм |", "|---|---:|",
              f"| 1 | {local_buckets['1']} |",
              f"| 2 | {local_buckets['2']} |",
              f"| 3–5 | {local_buckets['3-5']} |",
              f"| >5 или недоступен | {local_buckets['>5 or unavailable']} |", "",
              "Квота 1/2 может напрямую поднять лишь норму, чей подходящий чанк "
              "стоит в первых 1/2 позициях статьи по текущему RRF. Это не гарантирует "
              "попадания после бюджета: зарезервированные чанки тоже конкурируют за токены.", "",
              "## Вывод", "",
              f"Простое сокращение списка статей не помогает: top-3 исключает "
              f"{data[(3, 0)]['article_miss']}/173 точных gold-вхождений уже на этапе статей, "
              f"top-5 — {data[(5, 0)]['article_miss']}/173. При прежнем top-10 резерв 1 чанка "
              f"меняет попадания @20 с {base['selected_labels']} на {q1['selected_labels']}, "
              f"после бюджета с {base['budget_labels']} на {q1['budget_labels']}, "
              f"а число полностью найденных кейсов с {base['budget_cases_all']} "
              f"на {q1['budget_cases_all']}. Резерв 2 чанков даёт {q2['budget_labels']}/173 "
              f"после бюджета и {q2['budget_cases_all']}/130 полных кейса. "
              + ("Ни один вариант сетки не превзошёл исходный по этим двум итоговым метрикам."
                 if no_better else "Часть вариантов улучшила хотя бы одну итоговую метрику; нужна покейсовая проверка."), "",
              f"Лишь {local_buckets['1'] + local_buckets['2']} из {len(recoverable)} "
              "пропущенных при top-10 норм имеют подходящий чанк в первых двух позициях "
              f"своей статьи; у {local_buckets['>5 or unavailable']} он ниже пятой позиции. Поэтому квота "
              "1–2 чанка в текущем RRF не решает основную проблему. Следующий предмет "
              "диагностики — локализация нормы внутри найденной статьи и распределение "
              "общего бюджета между статьями. Переранжирование статей в этот эксперимент "
              "не входило; текущую квоту внедрять не следует.", "",
              "## Воспроизведение", "",
              "```bash", ".venv/bin/python scripts/eval_exact_norm_funnel.py",
              ".venv/bin/python scripts/eval_article_chunk_quota.py", "```", "",
              "Покейсовая таблица и список выбранных chunk ID — в gitignored "
              "`data/analysis/article_chunk_quota_dev.jsonl`; метаданные — в соседнем `.meta.json`. "
              "После первого прогона отчёт можно собрать с `--report-only`.", "",
              "Хеши входов:", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- `prior_trace`: `{meta['prior_trace_sha256']}`",
              f"- `chunk_fingerprint`: `{meta['chunk_fingerprint']}`", "",
              "Это исследовательская сетка на dev, а не оценка обобщения выбранного варианта. "
              "Для 31 нормы, остающейся ниже top-20 даже при gold-фильтре статей, "
              "нужна отдельная проверка поиска внутри статьи.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--combined-cases", type=Path, default=ANALYSIS / "simple_scenario_combined.jsonl")
    parser.add_argument("--article-ranking", type=Path, default=ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--cache-dir", type=Path, default=ANALYSIS / "dense_exact_norm_m700")
    parser.add_argument("--prior-trace", type=Path, default=ANALYSIS / "exact_norm_funnel_dev.jsonl")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article_chunk_quota_dev.jsonl")
    parser.add_argument("--meta", type=Path, default=ANALYSIS / "article_chunk_quota_dev.meta.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article_chunk_quota_dev.md")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(ANALYSIS.resolve()) or not args.meta.resolve().is_relative_to(ANALYSIS.resolve()):
        raise ValueError("detailed case results must stay under gitignored data/analysis")
    prior = prior_baseline(args.prior_trace)
    if args.report_only:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        if meta["trace_sha256"] != sha256(args.out) or meta["prior_trace_sha256"] != sha256(args.prior_trace):
            raise ValueError("trace or prior baseline changed")
        rows = read_jsonl(args.out)
        actual = {"norm_units": sha256(args.edition_dir / "norm_units.jsonl"),
                  "chunks": sha256(args.edition_dir / "chunks_structural_m700.jsonl"),
                  "queries": sha256(args.queries), "article_ranking": sha256(args.article_ranking),
                  "combined_cases": sha256(args.combined_cases)}
        if meta["input_sha256"] != actual:
            raise ValueError("frozen input hashes changed")
    else:
        meta, rows = evaluate(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        meta["trace_sha256"] = sha256(args.out)
        args.meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(meta, rows, prior), encoding="utf-8")
    print(f"wrote {args.report}; {len(rows)} detailed rows in {args.out}")


if __name__ == "__main__":
    main()
