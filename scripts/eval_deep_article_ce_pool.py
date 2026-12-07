#!/usr/bin/env python3
"""Dev-only test: extend a fixed CE pilot pool with local dense top-40 per article.

No gold enters the pool or scoring. Existing CE scores are reused for unchanged
candidates; only newly admitted original chunks are scored. Detailed rows stay
in gitignored data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.dense import DenseIndex, SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from index.rerank import SentenceTransformerCrossEncoder  # noqa: E402
from scripts.eval_contextual_chunk_rerank import (  # noqa: E402
    CE_MAX_LENGTH, CE_MODEL_ID, atomic_json, ce_order, evaluation_row,
)
from scripts.eval_exact_norm_funnel import (  # noqa: E402
    ANALYSIS, ARTICLE_METHOD, EDITION, STAGE, gold_cohort,
    load_inputs, ranked_indices, read_jsonl, resolved_gold_units, sha256,
)

LOCAL_DEPTH = 40
EXPECTED_PILOT = 30


def expand_pool(old_pool: list[int], article_order: list[str],
                local_dense: dict[str, list[int]], depth: int = LOCAL_DEPTH) -> list[int]:
    if depth <= 0 or len(article_order[:10]) != 10 or len(set(article_order[:10])) != 10:
        raise ValueError("invalid depth or article order")
    if len(old_pool) != len(set(old_pool)):
        raise ValueError("duplicate old candidate")
    result = list(old_pool)
    seen = set(result)
    for article in article_order[:10]:
        if article not in local_dense:
            raise ValueError(f"missing local ranking: {article}")
        for index in local_dense[article][:depth]:
            if index not in seen:
                result.append(index)
                seen.add(index)
    return result


def make_rows(case: dict, article_order: list[str], pool: list[int], scores: list[float],
              chunks: list, units: dict) -> list[dict]:
    order = ce_order(scores, pool)
    gold_units = resolved_gold_units(case, units)
    if gold_cohort(gold_units) != "all_specific":
        raise ValueError("pilot case lacks specific gold")
    return [evaluation_row(gold, case, article_order.index(article_key(gold.norm_id)) + 1,
                           "deep_ce_raw", order, pool, chunks, units) for gold in gold_units]


def summarize_rows(rows: list[dict]) -> dict:
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    return {
        "labels": len(rows), "cases": len(by_case),
        "candidate": sum(row["candidate_hit"] for row in rows),
        "selected": sum(row["selected_hit"] for row in rows),
        "budget": sum(row["budget_hit"] for row in rows),
        "strict": sum(row["strict_budget_hit"] for row in rows),
        "all_cases": sum(all(row["budget_hit"] for row in case_rows) for case_rows in by_case.values()),
        "losses": dict(sorted(Counter(row["first_loss"] for row in rows).items())),
    }


def report(state: dict, previous: dict, local_trace: Path) -> str:
    pilot_ids = previous["meta"]["pilot_ids"]
    if len(state["cases"]) != EXPECTED_PILOT or set(state["cases"]) != set(pilot_ids):
        raise ValueError("incomplete pilot")
    old_rows = [row for case_id in pilot_ids for row in previous["ce_rows"][case_id]
                if row["method"] == "ce_raw"]
    new_rows = [row for case_id in pilot_ids for row in state["cases"][case_id]["rows"]]
    old = summarize_rows(old_rows)
    new = summarize_rows(new_rows)
    if old["labels"] != new["labels"] or old["cases"] != new["cases"] or old["labels"] != 40:
        raise ValueError("pilot labels changed")
    old_by_key = {(row["case_id"], row["gold_norm_id"]): row for row in old_rows}
    rescued = sum(row["budget_hit"] and not old_by_key[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                  for row in new_rows)
    harmed = sum(not row["budget_hit"] and old_by_key[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                 for row in new_rows)
    local = {(row["case_id"], row["gold_norm_id"]): row["hierarchy_rank"]
             for row in read_jsonl(local_trace)
             if row["cohort"] == "all_specific" and row["query_variant"] == "argument_claim" and row["method"] == "dense"}
    full = [row for row in previous["full_rows"] if row["method"] == "raw_rrf"]
    if len(full) != 173 or len(local) != 173:
        raise ValueError("full dev cohort changed")
    for row in new_rows:
        key = (row["case_id"], row["gold_norm_id"])
        expected_candidate = row["article_rank"] <= 10 and (
            old_by_key[key]["candidate_hit"] or local[key] <= LOCAL_DEPTH)
        if row["candidate_hit"] != expected_candidate:
            raise ValueError(f"expanded pool does not match local dense trace: {key}")
    lines = ["# Глубокий пул чанков внутри найденных статей · dev", "",
             "Фиксированы 139 dev-кейсов, top-10 статей, `m700`, запрос `argument_claim`, "
             "CE-модель и диагностический лимит 20 чанков / 3000 токенов. "
             "Основная диагностическая когорта: 130 кейсов, 173 точные gold-нормы. "
             "Holdout, генератор и рабочий pipeline не затронуты.", "",
             "## Потолок полноты пула на полном dev", "",
             "Пул исходного пилота — объединение глобальных raw/context RRF top-100. "
             "Расширение добавляет локальные dense top-K из каждой найденной статьи без gold. "
             "Эта таблица показывает только наличие нормы среди кандидатов, до CE и общего бюджета.", "",
             "| Пул | Нормы в кандидатах | Вне top-10 статей |", "|---|---:|---:|"]
    article_miss = sum(row["article_rank"] > 10 for row in full)
    for depth in (0, 5, 10, 20, 40):
        hit = sum(row["article_rank"] <= 10 and
                  (row["union_pool_hit"] or depth > 0 and local[(row["case_id"], row["gold_norm_id"])] <= depth)
                  for row in full)
        lines.append(f"| `global100_union + local_dense_{depth}` | {hit}/173 | {article_miss}/173 |")
    pilot_full = [row for row in full if row["case_id"] in set(pilot_ids)]
    if len(pilot_full) != 40:
        raise ValueError("pilot exact labels changed")
    sizes = [len(state["cases"][case_id]["pool_chunk_ids"]) for case_id in pilot_ids]
    added = [state["cases"][case_id]["added_count"] for case_id in pilot_ids]
    latencies = [state["cases"][case_id]["latency_ms"] / 1000 for case_id in pilot_ids]
    lines += ["", "## CE на тех же 30 кейсах", "",
              f"Старые CE scores переиспользованы; модель `{CE_MODEL_ID}` оценивала только новые "
              "чанки по исходному тексту. Пул на кейс: "
              f"{min(sizes)}–{max(sizes)}, среднее {statistics.mean(sizes):.1f}; "
              f"добавлено в среднем {statistics.mean(added):.1f} чанка. "
              f"Медиана дополнительного времени CE: {statistics.median(latencies):.1f} с/кейс (CPU).", "",
              "| Пул + CE | Норм в кандидатах | Норм @20 | Норм в бюджете | Все нормы в бюджете | Строгий ID |",
              "|---|---:|---:|---:|---:|---:|",
              f"| Исходный пул | {old['candidate']}/40 | {old['selected']}/40 | {old['budget']}/40 | "
              f"{old['all_cases']}/30 | {old['strict']}/40 |",
              f"| Расширенный пул | {new['candidate']}/40 | {new['selected']}/40 | {new['budget']}/40 | "
              f"{new['all_cases']}/30 | {new['strict']}/40 |", "",
              f"Парный обмен после бюджета: +{rescued} / -{harmed} норм к исходному CE. "
              "Одинаковые чанки получили те же сохранённые CE scores; различается только пул.", "",
              "| Первая причина | Исходный пул | Расширенный пул |", "|---|---:|---:|"]
    for reason, label in (("article_top10_miss", "Статья вне top-10"),
                          ("candidate_pool_miss", "Нормы нет в пуле"),
                          ("rank_top20_miss", "Норма ниже top-20"),
                          ("budget_miss", "Не вошла в 3000 токенов"),
                          ("found", "Найдена")):
        lines.append(f"| {label} | {old['losses'].get(reason, 0)} | {new['losses'].get(reason, 0)} |")
    newly_available = [row for row in new_rows
                       if old_by_key[(row["case_id"], row["gold_norm_id"])]["first_loss"] == "candidate_pool_miss"]
    if len(newly_available) != 14 or not all(row["candidate_hit"] for row in newly_available):
        raise ValueError("expected 14 recovered candidates in the pilot")
    lines += ["", "## Вывод", "",
              f"Все {len(newly_available)} норм, отсутствовавших в исходном пуле пилота, "
              f"стали кандидатами, но {sum(row['selected_hit'] for row in newly_available)} попали в CE top-20. "
              "Расширение пула само по себе не решило поиск точной нормы: в бюджете стало "
              f"{new['budget']}/40 вместо {old['budget']}/40, парный обмен +{rescued} / -{harmed}. "
              "В этой конфигурации ограничение сместилось с полноты кандидатов на ранжирование. "
              "Простой широкий пул с этой CE-моделью внедрять не следует. "
              "Следующая проверка должна отдельно улучшать оценку релевантности внутри статьи "
              "или распределение мест между статьями и измерять итог после бюджета, а не только recall пула. "
              "Вывод о CE относится к 30-кейсовому пилоту и проверенной модели.", "",
              "Для сравнения исходный global RRF без CE находил 11/40 норм в бюджете на тех же кейсах."]
    lines += ["", "## Воспроизведение", "",
              "```bash", ".venv/bin/python scripts/eval_deep_article_ce_pool.py",
              ".venv/bin/python scripts/eval_deep_article_ce_pool.py --report-only", "```", "",
              "Детальные результаты: gitignored `data/analysis/deep_article_ce_pool_dev.json`. "
              "Хеши предшествующего CE trace и локальных рангов:", "",
              f"- `prior_ce_trace`: `{state['meta']['previous_sha256']}`",
              f"- `local_dense_trace`: `{state['meta']['local_trace_sha256']}`", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--combined-cases", type=Path, default=ANALYSIS / "simple_scenario_combined.jsonl")
    parser.add_argument("--article-ranking", type=Path, default=ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--cache-dir", type=Path, default=ANALYSIS / "dense_exact_norm_m700")
    parser.add_argument("--ce-model", type=Path, default=ANALYSIS / "models/ru-reranker-edge-150m")
    parser.add_argument("--previous", type=Path, default=ANALYSIS / "contextual_chunk_rerank_k100_edge_dev.json")
    parser.add_argument("--local-trace", type=Path, default=ANALYSIS / "within_article_chunks_dev.jsonl")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "deep_article_ce_pool_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/deep_article_ce_pool_dev.md")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-ce-cases", type=int, default=None)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(ANALYSIS.resolve()):
        raise ValueError("trace must stay in gitignored data/analysis")
    if args.batch_size <= 0 or args.max_ce_cases is not None and not 1 <= args.max_ce_cases <= EXPECTED_PILOT:
        raise ValueError("invalid batch size or pilot limit")
    previous = json.loads(args.previous.read_text(encoding="utf-8"))
    if sha256(args.ce_model / "model.safetensors") != previous["meta"]["ce_model_sha256"]:
        raise ValueError("cross-encoder weights differ from previous pilot")
    queries, cases, article_trace, chunks, units, meta = load_inputs(args)
    pilot_ids = previous["meta"]["pilot_ids"]
    if len(pilot_ids) != EXPECTED_PILOT or len(previous["ce_rows"]) != EXPECTED_PILOT:
        raise ValueError("previous CE pilot incomplete")
    meta = {"input_sha256": meta["input_sha256"], "previous_sha256": sha256(args.previous),
            "local_trace_sha256": sha256(args.local_trace), "local_depth": LOCAL_DEPTH,
            "ce_model_sha256": previous["meta"]["ce_model_sha256"], "pilot_ids": pilot_ids}
    if args.out.exists():
        state = json.loads(args.out.read_text(encoding="utf-8"))
        if state["meta"] != meta:
            raise ValueError("saved experiment fingerprint differs")
    elif args.report_only:
        raise FileNotFoundError("no completed trace")
    else:
        state = {"meta": meta, "cases": {}}
    if not args.report_only:
        pilot_queries = {row["case_id"]: row["blind_query"] for row in queries if row["case_id"] in pilot_ids}
        cases_by_id = {case["case_id"]: case for case in cases}
        by_article: dict[str, list[int]] = defaultdict(list)
        for index, chunk in enumerate(chunks):
            by_article[article_key(chunk.norm_ids[0])].append(index)
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        dense = DenseIndex.load_cached(chunks, encoder, cache_dir=args.cache_dir,
                                       model_name=DENSE_MODEL, max_chunk=700)
        if dense is None:
            raise FileNotFoundError("corrected m700 dense cache missing")
        vectors = normalize(encoder.encode([pilot_queries[case_id] for case_id in pilot_ids], prefix=DENSE_QUERY_PREFIX))
        scorer = None
        for case_id, vector in zip(pilot_ids[:args.max_ce_cases], vectors, strict=False):
            if case_id in state["cases"]:
                continue
            articles = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
            scores = dense._vectors @ vector
            local = {article: ranked_indices(scores, by_article[article]) for article in articles[:10]}
            old_pool = previous["pools"][case_id]
            pool = expand_pool(old_pool, articles, local)
            allowed = set(index for article in articles[:10] for index in by_article[article])
            if not set(pool) <= allowed:
                raise ValueError("expanded pool escaped fixed article top-10")
            previous_scores = previous["ce_scores"][case_id]
            old_score_by_index = dict(zip(old_pool, previous_scores["scores"]["raw"], strict=True))
            added_indices = [index for index in pool if index not in old_score_by_index]
            if scorer is None:
                scorer = SentenceTransformerCrossEncoder(str(args.ce_model), max_length=CE_MAX_LENGTH,
                                                         batch_size=args.batch_size)
                if any(str(parameter.dtype) != "torch.float32" for parameter in scorer.model.model.parameters()):
                    raise ValueError("cross-encoder is not FP32")
            start = time.perf_counter()
            added_scores = scorer.score(pilot_queries[case_id], [chunks[index] for index in added_indices]) if added_indices else []
            latency_ms = (time.perf_counter() - start) * 1000
            score_by_index = old_score_by_index | dict(zip(added_indices, added_scores, strict=True))
            old_rows = make_rows(cases_by_id[case_id], articles, old_pool,
                                 [score_by_index[index] for index in old_pool], chunks, units)
            reference = [row for row in previous["ce_rows"][case_id] if row["method"] == "ce_raw"]
            if [(row["gold_norm_id"], row["budget_hit"], row["selected_rank"]) for row in old_rows] != [
                    (row["gold_norm_id"], row["budget_hit"], row["selected_rank"]) for row in reference]:
                raise ValueError(f"previous CE order differs: {case_id}")
            rows = make_rows(cases_by_id[case_id], articles, pool,
                             [score_by_index[index] for index in pool], chunks, units)
            state["cases"][case_id] = {"pool_chunk_ids": [chunks[index].chunk_id for index in pool],
                                       "added_count": len(added_indices), "latency_ms": latency_ms,
                                       "rows": rows}
            atomic_json(args.out, state)
            print(f"CE scored {len(state['cases'])}/{EXPECTED_PILOT}: {case_id} (+{len(added_indices)} chunks)", flush=True)
    if len(state["cases"]) == EXPECTED_PILOT:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report(state, previous, args.local_trace), encoding="utf-8")
        print(f"wrote {args.report}")
    else:
        print(f"pilot incomplete: {len(state['cases'])}/{EXPECTED_PILOT}; resume the same command")


if __name__ == "__main__":
    main()
