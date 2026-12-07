#!/usr/bin/env python3
"""Diagnose exact-norm rank when each gold article is searched independently.

Gold selects the article only for this oracle diagnostic. It never enters the
query or scores. Detailed complaint-linked results remain in gitignored data/.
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
    ANALYSIS, ARTICLE_METHOD, EDITION, STAGE, fuse_indices, gold_cohort,
    is_match, load_inputs, paired_queries, ranked_indices, read_jsonl,
    resolved_gold_units, sha256,
)

CUTOFFS = (1, 3, 5, 10, 20, 40)
METHODS = ("bm25", "dense", "rrf", "global_bm25_filtered", "global_rrf_filtered")


def local_rankings(
    query: str,
    dense_scores: np.ndarray,
    article_indices: list[int],
    local_bm25: Bm25Index,
    global_bm25_scores: np.ndarray,
    global_rrf_filtered: list[int] | None = None,
) -> dict[str, list[int]]:
    """Use article-specific BM25 IDF and reset RRF ranks within the article."""
    if not article_indices or len(article_indices) != len(local_bm25.chunks):
        raise ValueError("local index and chunk indices differ")
    local_scores = local_bm25._bm25.get_scores(tokenize(query))
    bm25 = [article_indices[i] for i in ranked_indices(local_scores, list(range(len(article_indices))))]
    dense = ranked_indices(dense_scores, article_indices)
    global_bm25 = ranked_indices(global_bm25_scores, article_indices)
    result = {
        "bm25": bm25,
        "dense": dense,
        "rrf": fuse_indices(dense, bm25),
        "global_bm25_filtered": global_bm25,
    }
    if global_rrf_filtered is not None:
        if set(global_rrf_filtered) != set(article_indices):
            raise ValueError("filtered global RRF must contain every chunk in the article")
        result["global_rrf_filtered"] = global_rrf_filtered
    return result


def first_rank(gold: NormUnit, order: list[int], chunks: list[Chunk], units: dict[str, NormUnit], *, strict: bool = False) -> int | None:
    return next((rank for rank, index in enumerate(order, 1)
                 if (gold.norm_id in chunks[index].norm_ids if strict else is_match(gold, chunks[index], units))), None)


def prior_rows(path: Path) -> dict[tuple[str, str, str], dict]:
    selected = [row for row in read_jsonl(path)
                if row["article_source"] == "predicted_top10" and row["method"] == "rrf"]
    lookup = {(row["case_id"], row["query_variant"], row["gold_norm_id"]): row for row in selected}
    if len(selected) != len(lookup) or len(lookup) != 356:
        raise ValueError("frozen exact-norm baseline needs 178 labels × 2 queries")
    return lookup


def quota_rows(path: Path) -> dict[tuple[str, str], dict]:
    selected = [row for row in read_jsonl(path) if row["article_count"] == 10 and row["quota"] == 0]
    lookup = {(row["case_id"], row["gold_norm_id"]): row for row in selected}
    if len(selected) != len(lookup) or len(lookup) != 178:
        raise ValueError("frozen quota baseline needs 178 labels")
    return lookup


def oracle_top20_misses(path: Path) -> set[tuple[str, str]]:
    selected = [row for row in read_jsonl(path)
                if row["cohort"] == "all_specific" and row["article_source"] == "oracle_gold"
                and row["query_variant"] == "argument_claim" and row["method"] == "rrf"]
    if len(selected) != 173:
        raise ValueError("frozen oracle control needs 173 primary labels")
    return {(row["case_id"], row["gold_norm_id"]) for row in selected if not row["top_k_hit"]["20"]}


def diagnose_local(gold: NormUnit, order: list[int], chunks: list[Chunk], units: dict[str, NormUnit]) -> dict:
    rank = first_rank(gold, order, chunks, units)
    strict = first_rank(gold, order, chunks, units, strict=True)
    matching = chunks[order[rank - 1]] if rank is not None else None
    return {
        "hierarchy_rank": rank,
        "strict_id_rank": strict,
        "matching_chunk_id": matching.chunk_id if matching else None,
        "matching_chunk_text": matching.text if matching else None,
        "span_coverage_20": covered_fraction([chunks[index] for index in order[:20]], (gold.char_start, gold.char_end)),
        "span_coverage_40": covered_fraction([chunks[index] for index in order[:40]], (gold.char_start, gold.char_end)),
    }


def evaluate(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    queries, cases, article_trace, chunks, units, meta = load_inputs(args)
    prior = prior_rows(args.prior_trace)
    quota = quota_rows(args.quota_trace)
    meta.update({
        "experiment": "article-specific BM25 IDF + local BM25/dense RRF; no article reranking",
        "prior_trace_sha256": sha256(args.prior_trace),
        "quota_trace_sha256": sha256(args.quota_trace),
        "cutoffs": list(CUTOFFS),
        "diagnostic": "gold article selects the independent local search; no gold in query or scoring",
    })
    chunk_articles = [article_key(chunk.norm_ids[0]) for chunk in chunks]
    if any(any(article_key(norm_id) != chunk_articles[index] for norm_id in chunk.norm_ids)
           for index, chunk in enumerate(chunks)):
        raise ValueError("experiment requires single-article structural chunks")
    by_article: dict[str, list[int]] = defaultdict(list)
    for index, article in enumerate(chunk_articles):
        by_article[article].append(index)
    local_bm25 = {article: Bm25Index([chunks[index] for index in indices])
                  for article, indices in by_article.items()}
    global_bm25 = Bm25Index(chunks)
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=args.cache_dir,
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("corrected m700 dense cache missing; run eval_exact_norm_funnel.py")
    paired = {row["case_id"]: paired_queries(row["blind_query"]) for row in queries}
    query_items = [(row["case_id"], variant, paired[row["case_id"]][variant])
                   for row in queries for variant in ("argument", "argument_claim")]
    query_vectors = normalize(encoder.encode([item[2] for item in query_items], prefix=DENSE_QUERY_PREFIX))
    cases_by_id = {case["case_id"]: case for case in cases}
    rows: list[dict] = []
    for (case_id, variant, query), vector in zip(query_items, query_vectors, strict=True):
        case = cases_by_id[case_id]
        gold_units = resolved_gold_units(case, units)
        cohort = gold_cohort(gold_units)
        article_order = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
        gold_articles = sorted({article_key(unit.norm_id) for unit in gold_units if unit.level != "article"})
        global_scores = global_bm25._bm25.get_scores(tokenize(query))
        dense_scores = dense._vectors @ vector
        top10_indices = sorted(index for article in article_order[:10] for index in by_article.get(article, []))
        if gold_articles and top10_indices:
            global_bm25_order = ranked_indices(global_scores, top10_indices)
            global_dense_order = ranked_indices(dense_scores, top10_indices)
            global_rrf_order = fuse_indices(global_dense_order, global_bm25_order)
        else:
            global_rrf_order = []
        for article in gold_articles:
            if article not in by_article:
                raise ValueError(f"gold article has no chunks: {article}")
            article_rank = article_order.index(article) + 1
            indices = by_article[article]
            filtered = [index for index in global_rrf_order if chunk_articles[index] == article] if article_rank <= 10 else None
            rankings = local_rankings(query, dense_scores, indices, local_bm25[article], global_scores, filtered)
            for gold in gold_units:
                if gold.level == "article" or article_key(gold.norm_id) != article:
                    continue
                key = (case_id, variant, gold.norm_id)
                if key not in prior:
                    raise ValueError(f"gold label differs from frozen baseline: {key}")
                for method, order in rankings.items():
                    result = diagnose_local(gold, order, chunks, units)
                    rows.append({
                        "case_id": case_id, "case_group_id": case["case_group_id"], "cohort": cohort,
                        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                        "gold_article": article, "article_rank": article_rank, "article_chunks": len(indices),
                        "query_variant": variant, "method": method, **result,
                    })
                    if method == "global_rrf_filtered":
                        reference = quota[(case_id, gold.norm_id)]
                        if variant == "argument_claim" and result["hierarchy_rank"] != reference["local_article_rank"]:
                            raise ValueError(f"filtered global RRF rank differs from quota trace: {key}")
    primary = [row for row in rows if row["cohort"] == "all_specific"]
    if len({row["case_id"] for row in primary}) != 130:
        raise ValueError("expected 130 fully specific dev cases")
    for variant in ("argument", "argument_claim"):
        for method in METHODS:
            sample = [row for row in primary if row["query_variant"] == variant and row["method"] == method]
            if len(sample) not in (156, 173):
                raise ValueError(f"incomplete local diagnostic: {variant}/{method}: {len(sample)}")
            if method == "global_rrf_filtered" and len(sample) != 156:
                raise ValueError("filtered global RRF must be limited to gold articles in top-10")
            if method != "global_rrf_filtered" and len(sample) != 173:
                raise ValueError("local diagnostic must include all 173 gold norms")
    meta["cases"] = len(queries)
    meta["primary_cases"] = 130
    meta["primary_labels"] = 173
    return meta, rows


def hits(rows: list[dict], cutoff: int) -> int:
    return sum(row["hierarchy_rank"] is not None and row["hierarchy_rank"] <= cutoff for row in rows)


def summarize(rows: list[dict], variant: str, method: str, *, present_only: bool = False) -> dict:
    sample = [row for row in rows if row["cohort"] == "all_specific"
              and row["query_variant"] == variant and row["method"] == method
              and (not present_only or row["article_rank"] <= 10)]
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in sample:
        by_case[row["case_id"]].append(row)
    return {
        "labels": len(sample), "cases": len(by_case),
        "hits": {k: hits(sample, k) for k in CUTOFFS},
        "all_case_hits": {k: sum(all(row["hierarchy_rank"] is not None and row["hierarchy_rank"] <= k
                                 for row in group) for group in by_case.values()) for k in CUTOFFS},
        "strict_20": sum(row["strict_id_rank"] is not None and row["strict_id_rank"] <= 20 for row in sample),
        "mean_span_20": statistics.mean(row["span_coverage_20"] for row in sample),
    }


def rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "unavailable"
    if rank <= 3:
        return "1-3"
    if rank <= 10:
        return "4-10"
    if rank <= 20:
        return "11-20"
    if rank <= 40:
        return "21-40"
    return ">40"


def render_report(meta: dict, rows: list[dict], prior: dict[tuple[str, str, str], dict],
                  oracle_misses: set[tuple[str, str]]) -> str:
    primary = [row for row in rows if row["cohort"] == "all_specific"]
    chosen = [row for row in primary if row["query_variant"] == "argument_claim" and row["method"] == "rrf"]
    misses = {(row["case_id"], row["gold_norm_id"]) for row in chosen
              if prior[(row["case_id"], "argument_claim", row["gold_norm_id"])]["first_loss"] == "chunk_top20_miss"}
    if len(misses) != 92:
        raise ValueError("frozen baseline must have 92 chunk top-20 losses")
    hard_misses = misses & oracle_misses
    if len(hard_misses) != 31:
        raise ValueError("frozen baseline must have 31 losses even with oracle article set")
    baseline_filtered = {(row["case_id"], row["gold_norm_id"]): row for row in primary
                         if row["query_variant"] == "argument_claim" and row["method"] == "global_rrf_filtered"}
    by_method = {(row["case_id"], row["gold_norm_id"], row["method"]): row for row in primary
                 if row["query_variant"] == "argument_claim"}
    lines = [
        "# Локальный поиск чанков внутри статьи · dev", "",
        "Диагностика на тех же 139 dev-кейсах, 130 полностью размеченных до части/пункта "
        "(173 gold-нормы). Для каждого gold-указания выбирается его статья и все её `m700`-чанки. "
        "Это oracle-контроль второго этапа: gold определяет только статью, а не запрос или оценку чанка. "
        "Holdout, генератор и рабочий pipeline не затронуты.", "",
        "BM25 пересчитывает IDF по чанкам одной статьи. Dense использует прежние векторы и cosine. "
        "RRF k=30 объединяет локальные BM25 и dense с весами 1:1. "
        "Для контроля приведены глобальный BM25, отфильтрованный до статьи, и глобальный "
        "RRF по фиксированным top-10 статьям, отфильтрованный до gold-статьи. "
        "Рейтинг статей сохранён из `article23_cards_dev.json`.", "",
        "## Внутри gold-статьи: все 173 нормы", "",
        "| Запрос | Ранжирование | @1 | @3 | @5 | @10 | @20 | @40 | Все нормы @20 | Строгий ID @20 | Покрытие текста @20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in ("argument", "argument_claim"):
        for method in ("bm25", "dense", "rrf", "global_bm25_filtered"):
            item = summarize(rows, variant, method)
            lines.append(f"| `{variant}` | `{method}` | " + " | ".join(f"{item['hits'][k]}/173" for k in CUTOFFS)
                         + f" | {item['all_case_hits'][20]}/130 | {item['strict_20']}/173 | {item['mean_span_20']:.3f} |")
    lines += ["", "Покрытие текста — средняя доля исходного gold-фрагмента, перекрытая первыми 20 чанками "
              "его статьи. Иерархическое попадание части допускает дочерний пункт; строгий ID требует "
              "совпадения идентификатора. Локальный @K не равен качеству итогового top-20 по десяти статьям.", "",
              "## При найденной статье в фиксированном top-10", "",
              "В 130 основных кейсах 156 из 173 gold-норм относятся к статье, уже найденной первым этапом. "
              "Это рабочая область для более глубокого поиска; 17 норм за пределами top-10 здесь исключены "
              "из знаменателя. Запрос — `argument_claim`.", "",
              "| Локальное ранжирование | @3 | @10 | @20 | @40 |",
              "|---|---:|---:|---:|---:|"]
    for method in ("global_bm25_filtered", "global_rrf_filtered", "bm25", "dense", "rrf"):
        item = summarize(rows, "argument_claim", method, present_only=True)
        lines.append(f"| `{method}` | " + " | ".join(f"{item['hits'][k]}/156" for k in (3, 10, 20, 40)) + " |")
    present_keys = {(row["case_id"], row["gold_norm_id"]) for row in chosen if row["article_rank"] <= 10}
    dense_vs_rrf = Counter(
        (by_method[(case_id, norm_id, "dense")]["hierarchy_rank"] <= 20,
         by_method[(case_id, norm_id, "rrf")]["hierarchy_rank"] <= 20)
        for case_id, norm_id in present_keys
    )
    lines += ["", "`global_bm25_filtered` и `global_rrf_filtered` — прежние общие выдачи, "
              "оставленные в порядке чанков одной статьи. "
              "Даже высокий локальный @20 не означает, что эти чанки попадут в общий лимит 20/3000. "
              f"По сравнению с локальным RRF dense возвращает на @20 {dense_vs_rrf[(True, False)]} "
              f"ранее пропущенных норм и теряет {dense_vs_rrf[(False, True)]}; чистая разница — "
              f"{dense_vs_rrf[(True, False)] - dense_vs_rrf[(False, True)]:+d} из 156.", "",
              "## Нормы, потерянные общим top-20 при найденной статье", "",
              "Ниже — те же 92 нормы из предыдущего отчёта. В каждой строке показано, "
              "насколько глубоко в gold-статье лежит лучший подходящий чанк при запросе `argument_claim`.", "",
              "| Локальное ранжирование | @3 | @10 | @20 | @40 | Медиана ранга |",
              "|---|---:|---:|---:|---:|---:|",]
    for method in ("global_rrf_filtered", "global_bm25_filtered", "bm25", "dense", "rrf"):
        subset = [by_method[(case_id, norm_id, method)] for case_id, norm_id in sorted(misses)]
        ranks = [row["hierarchy_rank"] for row in subset if row["hierarchy_rank"] is not None]
        lines.append(f"| `{method}` | " + " | ".join(f"{hits(subset, k)}/92" for k in (3, 10, 20, 40))
                     + f" | {statistics.median(ranks):g} |")
    old = [baseline_filtered[key] for key in sorted(misses)]
    new = [by_method[(case_id, norm_id, "rrf")] for case_id, norm_id in sorted(misses)]
    rescued20 = sum(a["hierarchy_rank"] > 20 and b["hierarchy_rank"] <= 20 for a, b in zip(old, new, strict=True))
    harmed20 = sum(a["hierarchy_rank"] <= 20 and b["hierarchy_rank"] > 20 for a, b in zip(old, new, strict=True))
    distribution = Counter(rank_bucket(row["hierarchy_rank"]) for row in new)
    lines += ["", f"Смена отфильтрованного глобального RRF на локальный RRF в этой группе "
              f"переводит {rescued20}/92 норм из-за локального top-20 внутрь него и {harmed20}/92 в обратном направлении. "
              "Это перестановка внутри gold-статьи, не прирост итогового контекста.", "",
              "Распределение 92 рангов локального RRF: "
              + ", ".join(f"{label}: {distribution[label]}" for label in ("1-3", "4-10", "11-20", "21-40", ">40", "unavailable")) + ".", "",
              "## Нормы ниже top-20 даже с oracle-набором статей", "",
              "Из 92 пропусков 31 остаётся ниже top-20, когда общий RRF ограничен набором gold-статей. "
              "Локальный поиск по одной gold-статье даёт для них:", "",
              "| Ранжирование одной статьи | @10 | @20 | @40 |",
              "|---|---:|---:|---:|"]
    for method in ("bm25", "dense", "rrf"):
        subset = [by_method[(case_id, norm_id, method)] for case_id, norm_id in sorted(hard_misses)]
        lines.append(f"| `{method}` | " + " | ".join(f"{hits(subset, k)}/31" for k in (10, 20, 40)) + " |")
    lines += ["", "Поскольку oracle-набор может включать несколько gold-статей, поиск по одной "
              "статье снимает и конкуренцию между ними. Dense даёт больше локальных попаданий @20, "
              "чем RRF; это направление для проверки при реальном объединении статей, а не готовый "
              "выигрыш итогового retrieval.", "",
              "## Что ограничивает следующий шаг", "",
              "Для применения локального поиска к фиксированному top-10 нужно ещё выбрать, сколько "
              "чанков брать из каждой статьи и как объединять их в общий лимит 20 чанков / 3000 токенов. "
              "Здесь gold-статья известна только оценщику; числам локального поиска нельзя приписывать "
              "качество рабочего retrieval. Следующий эксперимент — объединение локальных кандидатов "
              "без gold и при неизменном рейтинге статей, затем анализ конкретных ошибок ниже top-20.", "",
              "## Воспроизведение", "",
              "```bash", ".venv/bin/python scripts/eval_within_article_chunks.py",
              ".venv/bin/python scripts/eval_within_article_chunks.py --report-only", "```", "",
              "Покейсовые ранги и найденный текст: gitignored `data/analysis/within_article_chunks_dev.jsonl`; "
              "метаданные: соседний `.meta.json`. Обе таблицы отчёта строятся из сохранённого trace.", "",
              "SHA-256 входов:", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- `prior_trace`: `{meta['prior_trace_sha256']}`",
              f"- `quota_trace`: `{meta['quota_trace_sha256']}`",
              f"- `chunk_fingerprint`: `{meta['chunk_fingerprint']}`", ""]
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
    parser.add_argument("--quota-trace", type=Path, default=ANALYSIS / "article_chunk_quota_dev.jsonl")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "within_article_chunks_dev.jsonl")
    parser.add_argument("--meta", type=Path, default=ANALYSIS / "within_article_chunks_dev.meta.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/within_article_chunks_dev.md")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(ANALYSIS.resolve()) or not args.meta.resolve().is_relative_to(ANALYSIS.resolve()):
        raise ValueError("case-level trace must stay in gitignored data/analysis")
    prior = prior_rows(args.prior_trace)
    oracle_misses = oracle_top20_misses(args.prior_trace)
    if args.report_only:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        actual = {"norm_units": sha256(args.edition_dir / "norm_units.jsonl"),
                  "chunks": sha256(args.edition_dir / "chunks_structural_m700.jsonl"),
                  "queries": sha256(args.queries), "article_ranking": sha256(args.article_ranking),
                  "combined_cases": sha256(args.combined_cases)}
        if (meta["input_sha256"] != actual or meta["prior_trace_sha256"] != sha256(args.prior_trace)
                or meta["quota_trace_sha256"] != sha256(args.quota_trace)
                or meta["trace_sha256"] != sha256(args.out)):
            raise ValueError("frozen input or local diagnostic trace changed")
        rows = read_jsonl(args.out)
    else:
        meta, rows = evaluate(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        meta["trace_sha256"] = sha256(args.out)
        args.meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(meta, rows, prior, oracle_misses), encoding="utf-8")
    print(f"wrote {args.report}; {len(rows)} detailed rows in {args.out}")


if __name__ == "__main__":
    main()
