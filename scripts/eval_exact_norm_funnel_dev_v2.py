#!/usr/bin/env python3
"""Re-evaluate frozen article/chunk rankings against audited dev gold v2.

Only gold labels and one rejected argument differ from the original experiment.
No holdout examples or gold labels enter the BM25/dense ranking queries.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

import numpy as np

if __package__:
    from scripts import eval_exact_norm_funnel as base
    from scripts.build_argument_gold_dev_v2 import AUDIT, META as AUDITED_META, OUT as AUDITED_CASES, sha256, read_jsonl
else:
    import eval_exact_norm_funnel as base
    from build_argument_gold_dev_v2 import AUDIT, META as AUDITED_META, OUT as AUDITED_CASES, sha256, read_jsonl
from index.bm25 import Bm25Index, tokenize
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data/analysis"
OUT = ANALYSIS / "exact_norm_funnel_dev_gold_v2.jsonl"
META = ANALYSIS / "exact_norm_funnel_dev_gold_v2.meta.json"
REPORT = ROOT / "evals/reports/exact_norm_funnel_dev_gold_v2.md"


def load_audited(args: argparse.Namespace) -> tuple[list[dict], list[dict], dict, list, dict, dict]:
    queries, frozen_cases, article_trace, chunks, units, meta = base.load_inputs(args)
    audit_meta = json.loads(args.audited_meta.read_text(encoding="utf-8"))
    if (audit_meta["version"] != "claim_specific_dev_v2"
            or audit_meta["output_sha256"] != sha256(args.audited_cases)
            or audit_meta["input_sha256"]["argument_gold_audit"] != sha256(args.audit)
            or audit_meta["input_sha256"]["combined_cases"] != meta["input_sha256"]["combined_cases"]
            or audit_meta["input_sha256"]["norm_units"] != meta["input_sha256"]["norm_units"]):
        raise ValueError("audited dev dataset does not match frozen inputs")
    cases = read_jsonl(args.audited_cases)
    by_id = {row["case_id"]: row for row in cases}
    frozen_ids = {row["case_id"] for row in frozen_cases}
    if (len(by_id) != len(cases) or len(cases) != audit_meta["cases"]
            or not set(by_id) <= frozen_ids or any(row["split"] != "dev" for row in cases)):
        raise ValueError("invalid audited dev case IDs")
    query_rows = [row for row in queries if row["case_id"] in by_id]
    if len(query_rows) != len(cases):
        raise ValueError("audited cases have no frozen queries")
    meta["schema_version"] = 2
    meta["gold_audit_version"] = audit_meta["version"]
    meta["gold_audit_sha256"] = audit_meta["input_sha256"]["argument_gold_audit"]
    meta["audited_cases_sha256"] = sha256(args.audited_cases)
    meta["audited_cases"] = audit_meta["cases"]
    meta["changed_cases"] = audit_meta["changed_cases"]
    meta["excluded_cases"] = audit_meta["excluded_cases"]
    meta["excluded_case_ids"] = audit_meta["excluded_ids"]
    meta["excluded_reasons"] = audit_meta["excluded_reasons"]
    article_hits, article_recalls = [], []
    for case in cases:
        ranking = article_trace["rankings"][case["case_id"] + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        gold_articles = {f"art.{value}" for value in case["target"]["gold_articles"]}
        found = gold_articles & set(ranking[:10])
        article_hits.append(bool(found))
        article_recalls.append(len(found) / len(gold_articles))
    meta["article_hit_at_10"] = sum(article_hits)
    meta["article_recall_at_10"] = statistics.mean(article_recalls)
    return query_rows, cases, article_trace, chunks, units, meta


def evaluate(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    queries, cases, article_trace, chunks, units, meta = load_audited(args)
    cases_by_id = {row["case_id"]: row for row in cases}
    by_article: dict[str, list[int]] = defaultdict(list)
    for index, chunk in enumerate(chunks):
        for article in {article_key(norm_id) for norm_id in chunk.norm_ids}:
            by_article[article].append(index)
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.build(chunks, encoder, cache_dir=args.cache_dir,
                             model_name=DENSE_MODEL, max_chunk=700)
    bm25 = Bm25Index(chunks)
    paired = {row["case_id"]: base.paired_queries(row["blind_query"]) for row in queries}
    query_items = [(row["case_id"], variant, paired[row["case_id"]][variant])
                   for row in queries for variant in ("argument", "argument_claim")]
    query_vectors = normalize(encoder.encode([item[2] for item in query_items], prefix=DENSE_QUERY_PREFIX))
    meta["dense_cache_dir"] = str(args.cache_dir)
    meta["dense_truncated_chunks"] = dense.truncated
    rows: list[dict] = []
    article_gold: list[dict] = []
    for (case_id, variant, query), vector in zip(query_items, query_vectors, strict=True):
        case = cases_by_id[case_id]
        ranking = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        gold_units = base.resolved_gold_units(case, units)
        cohort = base.gold_cohort(gold_units)
        if variant == "argument":
            for unit in gold_units:
                if unit.level == "article":
                    article = article_key(unit.norm_id)
                    article_gold.append({"case_id": case_id, "gold_norm_id": unit.norm_id,
                                         "article_rank": ranking.index(article) + 1 if article in ranking else None,
                                         "cohort": cohort})
        bm25_scores = bm25._bm25.get_scores(tokenize(query))
        dense_scores = dense._vectors @ vector
        for article_source, articles in (("predicted_top10", ranking[:10]),
                                         ("oracle_gold", sorted({article_key(unit.norm_id) for unit in gold_units}))):
            indices = sorted({index for article in articles for index in by_article.get(article, [])})
            bm25_rank = base.ranked_indices(bm25_scores, indices)
            dense_rank = base.ranked_indices(dense_scores, indices)
            rankings = {"bm25": bm25_rank, "dense": dense_rank,
                        "rrf": base.fuse_indices(dense_rank, bm25_rank)}
            for method, ordered in rankings.items():
                ranked_chunks = [chunks[index] for index in ordered]
                for unit in gold_units:
                    if unit.level == "article":
                        continue
                    article = article_key(unit.norm_id)
                    predicted_rank = ranking.index(article) + 1 if article in ranking else None
                    article_rank = (predicted_rank if article_source == "predicted_top10"
                                    else articles.index(article) + 1)
                    matching_pool = [chunks[index] for index in by_article.get(article, [])]
                    diagnostic = base.diagnose(unit, article_rank, matching_pool, ranked_chunks, units)
                    rows.append({"case_id": case_id, "case_group_id": case["case_group_id"],
                                 "cohort": cohort, "gold_norm_id": unit.norm_id,
                                 "gold_level": unit.level, "gold_article": article,
                                 "query_variant": variant, "article_source": article_source,
                                 "method": method, "predicted_article_rank": predicted_rank,
                                 **diagnostic})
    meta["all_specific_cases"] = len({row["case_id"] for row in rows if row["cohort"] == "all_specific"})
    meta["mixed_article_cases"] = len({row["case_id"] for row in rows if row["cohort"] == "mixed_article_gold"})
    meta["excluded_article_gold"] = article_gold
    return meta, rows


def aggregate(rows: list[dict], source: str, variant: str, method: str) -> dict:
    selected = [row for row in rows if row["cohort"] == "all_specific" and row["article_source"] == source
                and row["query_variant"] == variant and row["method"] == method]
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        by_case[row["case_id"]].append(row)
    return {
        "labels": len(selected), "cases": len(by_case),
        "cutoffs": {str(k): {"label_hit": sum(row["top_k_hit"][str(k)] for row in selected),
                             "case_all_hit": sum(all(row["top_k_hit"][str(k)] for row in group)
                                                 for group in by_case.values()),
                             "strict_label_hit": sum(row["strict_id_rank"] is not None
                                                     and row["strict_id_rank"] <= k for row in selected)}
                    for k in base.CUTOFFS},
        "budget": {"label_hit": sum(row["budget_hit"] for row in selected),
                   "case_all_hit": sum(all(row["budget_hit"] for row in group)
                                       for group in by_case.values()),
                   "mean_span_coverage": statistics.mean(row["span_coverage_budget"] for row in selected)},
        "losses": dict(sorted(Counter(row["first_loss"] for row in selected).items())),
    }


def render_report(meta: dict, rows: list[dict]) -> str:
    primary = {source: {variant: {method: aggregate(rows, source, variant, method)
                                  for method in ("bm25", "dense", "rrf")}
                        for variant in ("argument", "argument_claim")}
               for source in ("predicted_top10", "oracle_gold")}
    chosen = primary["predicted_top10"]["argument_claim"]["rrf"]
    n, cases = chosen["labels"], chosen["cases"]
    lines = ["# Точная норма после аудита gold · dev v2", "",
             f"Исправлены метки {meta['changed_cases']} кейсов, исключены {meta['excluded_cases']} кейса "
             "без положительного решения по выбранному доводу "
             f"(отклонён: {meta['excluded_reasons'].get('exclude_rejected_argument', 0)}, "
             "нет отдельного положительного вывода: "
             f"{meta['excluded_reasons'].get('exclude_no_claim_specific_finding', 0)}). "
             "Оценка охватывает "
             f"{meta['audited_cases']} dev-кейсов; основная когорта — {cases} кейсов, {n} норм. "
             "Holdout не использован. Исходный v1-набор и его отчёт сохранены отдельно.", "",
             f"Рейтинг статей и запросы заморожены по v1: `{base.STAGE}` / `{base.ARTICLE_METHOD}`; "
             f"новый gold даёт article Hit@10 {meta['article_hit_at_10']}/{meta['audited_cases']}, "
             f"Recall@10 {meta['article_recall_at_10']:.3f}. Чанки `m700`, BM25/dense/RRF, "
             f"RRF k={base.RRF_K}, бюджет {base.MAX_CHUNKS} чанков / {base.TOKEN_BUDGET} токенов.", "",
             "| Статьи | Запрос | Метод | Нормы @1 | @3 | @5 | @10 | @20 | Все нормы @20 | Бюджет: нормы | Бюджет: кейсы |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for source in ("predicted_top10", "oracle_gold"):
        for variant in ("argument", "argument_claim"):
            for method in ("bm25", "dense", "rrf"):
                result = primary[source][variant][method]
                values = [f"{result['cutoffs'][str(k)]['label_hit']}/{n}" for k in base.CUTOFFS]
                lines.append(f"| `{source}` | `{variant}` | `{method}` | " + " | ".join(values) +
                             f" | {result['cutoffs']['20']['case_all_hit']}/{cases} | "
                             f"{result['budget']['label_hit']}/{n} | "
                             f"{result['budget']['case_all_hit']}/{cases} |")
    lines += ["", "## Первая причина потери", "",
              "Для `predicted_top10` + `argument_claim` + `rrf`:", "",
              "| Причина | Норм |", "|---|---:|"]
    for key, label in (("no_structural_chunk", "Нет структурного чанка"),
                       ("article_top10_miss", "Статья вне top-10"),
                       ("chunk_top20_miss", "Чанк ниже top-20"),
                       ("budget_miss", "Чанк вне бюджета"),
                       ("found", "Норма в бюджете")):
        lines.append(f"| {label} | {chosen['losses'].get(key, 0)} |")
    lines += ["", f"Строгое совпадение ID @20: {chosen['cutoffs']['20']['strict_label_hit']}/{n}; "
              f"среднее покрытие фрагмента в бюджете: {chosen['budget']['mean_span_coverage']:.3f}. "
              f"Article-level меток вне основной метрики: {len(meta['excluded_article_gold'])}.", "",
              "Смена знаменателя отражает исправление разметки, а не улучшение retrieval. "
              "Для сравнения методов выдача статей, запросы, корпус, чанки и dense-кеш те же, что в v1. "
              "Проверены обнаруженные несоответствия выбранному доводу; неизменённые метки "
              "автоматически не считаются повторно верифицированными.", "",
              "## Воспроизведение", "",
              "```bash", ".venv/bin/python scripts/build_argument_gold_dev_v2.py",
              ".venv/bin/python scripts/eval_exact_norm_funnel_dev_v2.py", "```", "",
              "Подробная локальная разметка, версия набора и trace хранятся в gitignored "
              "`data/analysis/`. Исходные решения и строки доказательств записаны в "
              "`argument_gold_dev_v2.jsonl`.", "",
              "SHA-256 входов:", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- `gold_audit`: `{meta['gold_audit_sha256']}`",
              f"- `audited_cases`: `{meta['audited_cases_sha256']}`", "",
              f"Dense-модель `{meta['model']}`; усечённых чанков: {meta['dense_truncated_chunks']}.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=base.ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--combined-cases", type=Path, default=base.ANALYSIS / "simple_scenario_combined.jsonl")
    parser.add_argument("--article-ranking", type=Path, default=base.ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--edition-dir", type=Path, default=base.EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--cache-dir", type=Path, default=ANALYSIS / "dense_exact_norm_m700")
    parser.add_argument("--audited-cases", type=Path, default=AUDITED_CASES)
    parser.add_argument("--audited-meta", type=Path, default=AUDITED_META)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--meta", type=Path, default=META)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not all(path.resolve().is_relative_to(ANALYSIS.resolve()) for path in (args.out, args.meta)):
        raise ValueError("detailed case results must stay under gitignored data/analysis")
    if args.report_only:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        if (meta["trace_sha256"] != sha256(args.out)
                or meta["audited_cases_sha256"] != sha256(args.audited_cases)
                or meta["gold_audit_sha256"] != sha256(args.audit)
                or meta["input_sha256"] != {
                    "norm_units": sha256(args.edition_dir / "norm_units.jsonl"),
                    "chunks": sha256(args.edition_dir / "chunks_structural_m700.jsonl"),
                    "queries": sha256(args.queries),
                    "article_ranking": sha256(args.article_ranking),
                    "combined_cases": sha256(args.combined_cases),
                }):
            raise ValueError("audited trace inputs changed")
        rows = read_jsonl(args.out)
    else:
        meta, rows = evaluate(args)
        args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        meta["trace_sha256"] = sha256(args.out)
        args.meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(render_report(meta, rows), encoding="utf-8")
    print(f"wrote {args.report}; {len(rows)} detailed rows")


if __name__ == "__main__":
    main()
