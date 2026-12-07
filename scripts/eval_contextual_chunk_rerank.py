#!/usr/bin/env python3
"""Dev diagnosis of contextual chunk retrieval and cross-encoder reranking.

The article top-10 and m700 evidence text are fixed. Context is used only for
BM25/CE scoring; original law chunks are packed into the diagnostic budget.
Case-level traces and CE scores remain under gitignored data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.chunking_roles import covered_fraction  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from index.rerank import SentenceTransformerCrossEncoder  # noqa: E402
from schemas.corpus import Chunk, NormUnit  # noqa: E402
from scripts.eval_exact_norm_funnel import (  # noqa: E402
    ANALYSIS, ARTICLE_METHOD, EDITION, MAX_CHUNKS, STAGE,
    budget_pack, fuse_indices, gold_cohort, is_match, load_inputs,
    ranked_indices, read_jsonl, resolved_gold_units, sha256,
)

POOL_K = 100
PILOT_CASES = 30
SAMPLE_SEED = "20261201:context-rerank"
CE_MODEL_ID = "sshalimov04/ru-reranker-edge-150m"
CE_MAX_LENGTH = 768
PARENT_LEAD_MAX_CHARS = 300
FULL_METHODS = ("raw_rrf", "context_rrf")
PILOT_METHODS = FULL_METHODS + ("ce_raw", "ce_context")


def article_context(chunk: Chunk, units: dict[str, NormUnit], first_point_by_part: dict[str, NormUnit]) -> str:
    """Add only source-derived article title, locator and parent-part preamble."""
    norm = units[chunk.norm_ids[0]]
    article = units[article_key(norm.norm_id).replace("art.", f"44FZ:{norm.edition_id}:art.", 1)]
    title = article.title or article.text.splitlines()[0]
    lines = [f"Статья {article.article}. {title}."]
    if norm.part is not None:
        lines.append(f"Часть {norm.part}.")
    if norm.level == "point":
        lines.append(f"Пункт {norm.point}.")
        parent = units[norm.parent_norm_id]
        first = first_point_by_part.get(parent.norm_id)
        if first is not None:
            lead_end = first.char_start - parent.char_start
            if not 0 <= lead_end <= len(parent.text):
                raise ValueError(f"parent lead span invalid: {parent.norm_id}")
            lead = parent.text[:lead_end].strip()
            if lead:
                lines.append("Вводная часть: " + lead[:PARENT_LEAD_MAX_CHARS].rstrip())
    return "\n".join(lines) + "\n" + chunk.text


def contextual_chunks(chunks: list[Chunk], units: dict[str, NormUnit]) -> list[Chunk]:
    first_point_by_part: dict[str, NormUnit] = {}
    for norm in units.values():
        if norm.level == "point" and norm.parent_norm_id is not None:
            parent_id = norm.parent_norm_id
            if parent_id not in first_point_by_part or norm.char_start < first_point_by_part[parent_id].char_start:
                first_point_by_part[parent_id] = norm
    result: list[Chunk] = []
    for chunk in chunks:
        if any(norm_id not in units for norm_id in chunk.norm_ids):
            raise ValueError(f"chunk references missing norm: {chunk.chunk_id}")
        if len({article_key(norm_id) for norm_id in chunk.norm_ids}) != 1:
            raise ValueError("contextual experiment requires single-article chunks")
        result.append(chunk.model_copy(update={"text": article_context(chunk, units, first_point_by_part)}))
    return result


def pool_union(raw: list[int], contextual: list[int], limit: int = POOL_K) -> list[int]:
    if limit <= 0:
        raise ValueError("candidate limit must be positive")
    seen: set[int] = set()
    result: list[int] = []
    for index in [*raw[:limit], *contextual[:limit]]:
        if index not in seen:
            result.append(index)
            seen.add(index)
    return result


def pilot_ids(cases: list[dict], units: dict[str, NormUnit]) -> list[str]:
    """Select 30 distinct dev groups by a fixed hash, before seeing rankings."""
    eligible = [case for case in cases if gold_cohort(resolved_gold_units(case, units)) == "all_specific"]
    ordered = sorted(eligible, key=lambda case: hashlib.sha256(
        f"{SAMPLE_SEED}:{case['case_group_id']}:{case['case_id']}".encode()).hexdigest())
    chosen: list[str] = []
    groups: set[str] = set()
    for case in ordered:
        group = case["case_group_id"]
        if group not in groups:
            chosen.append(case["case_id"])
            groups.add(group)
        if len(chosen) == PILOT_CASES:
            break
    if len(chosen) != PILOT_CASES:
        raise ValueError("not enough distinct primary dev groups for pilot")
    return chosen


def evaluation_row(gold: NormUnit, case: dict, article_rank: int, method: str,
                   order: list[int], pool: list[int], chunks: list[Chunk],
                   units: dict[str, NormUnit]) -> dict:
    selected = [chunks[index] for index in order[:MAX_CHUNKS]]
    packed = budget_pack(selected)
    candidate_hit = any(is_match(gold, chunks[index], units) for index in pool)
    selected_rank = next((rank for rank, chunk in enumerate(selected, 1) if is_match(gold, chunk, units)), None)
    budget_hit = any(is_match(gold, chunk, units) for chunk in packed)
    if article_rank > 10:
        reason = "article_top10_miss"
    elif not candidate_hit:
        reason = "candidate_pool_miss"
    elif selected_rank is None:
        reason = "rank_top20_miss"
    elif not budget_hit:
        reason = "budget_miss"
    else:
        reason = "found"
    matching = selected[selected_rank - 1] if selected_rank is not None else None
    return {
        "case_id": case["case_id"], "case_group_id": case["case_group_id"],
        "cohort": "all_specific", "gold_norm_id": gold.norm_id,
        "gold_level": gold.level, "gold_article": article_key(gold.norm_id),
        "article_rank": article_rank, "method": method,
        "candidate_hit": candidate_hit, "selected_hit": selected_rank is not None,
        "selected_rank": selected_rank, "budget_hit": budget_hit,
        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
        "span_coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
        "first_loss": reason,
        "matching_chunk_id": matching.chunk_id if matching else None,
        "matching_chunk_text": matching.text if matching else None,
        "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
        "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
    }


def frozen_baseline(path: Path) -> dict[tuple[str, str], dict]:
    selected = [row for row in read_jsonl(path)
                if row["cohort"] == "all_specific" and row["query_variant"] == "argument_claim"
                and row["article_source"] == "predicted_top10" and row["method"] == "rrf"]
    lookup = {(row["case_id"], row["gold_norm_id"]): row for row in selected}
    if len(selected) != len(lookup) or len(lookup) != 173:
        raise ValueError("expected 173 primary labels in frozen RRF baseline")
    return lookup


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def prepare(args: argparse.Namespace) -> tuple[dict, list[dict], dict, list[Chunk], list[Chunk], dict[str, NormUnit]]:
    queries, cases, article_trace, chunks, units, meta = load_inputs(args)
    if len(queries) != 139:
        raise ValueError("dev query count changed")
    model_path = args.ce_model / "model.safetensors"
    if not model_path.is_file():
        raise FileNotFoundError(f"local cross-encoder weights missing: {model_path}")
    meta.update({
        "experiment": "context BM25+fixed dense RRF, then equal-pool raw/context CE pilot",
        "prior_trace_sha256": sha256(args.prior_trace),
        "ce_model_id": CE_MODEL_ID, "ce_model_sha256": sha256(model_path),
        "ce_max_length": CE_MAX_LENGTH, "pool_k_per_arm": POOL_K,
        "pilot_seed": SAMPLE_SEED, "pilot_ids": pilot_ids(cases, units),
        "parent_lead_max_chars": PARENT_LEAD_MAX_CHARS,
        "budget_context": "original chunk text only; context used for scoring",
    })
    contextual = contextual_chunks(chunks, units)
    meta["context_fingerprint"] = hashlib.sha256("\0".join(chunk.text for chunk in contextual).encode()).hexdigest()
    return meta, queries, article_trace, chunks, contextual, units


def make_full_state(args: argparse.Namespace, meta: dict, queries: list[dict], article_trace: dict,
                    chunks: list[Chunk], contextual: list[Chunk], units: dict[str, NormUnit]) -> dict:
    cases = {case["case_id"]: case for case in read_jsonl(args.combined_cases) if case["split"] == "dev"}
    prior = frozen_baseline(args.prior_trace)
    by_article: dict[str, list[int]] = defaultdict(list)
    for index, chunk in enumerate(chunks):
        by_article[article_key(chunk.norm_ids[0])].append(index)
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=args.cache_dir,
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("corrected m700 dense cache missing; run eval_exact_norm_funnel.py")
    query_vectors = normalize(encoder.encode([row["blind_query"] for row in queries], prefix=DENSE_QUERY_PREFIX))
    raw_bm25 = Bm25Index(chunks)
    context_bm25 = Bm25Index(contextual)
    full_rows: list[dict] = []
    pools: dict[str, list[int]] = {}
    for query_row, vector in zip(queries, query_vectors, strict=True):
        case_id = query_row["case_id"]
        case = cases[case_id]
        article_order = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
        indices = sorted(index for article in article_order[:10] for index in by_article.get(article, []))
        dense_rank = ranked_indices(dense._vectors @ vector, indices)
        query_tokens = tokenize(query_row["blind_query"])
        raw_rank = fuse_indices(dense_rank, ranked_indices(raw_bm25._bm25.get_scores(query_tokens), indices))
        context_rank = fuse_indices(dense_rank, ranked_indices(context_bm25._bm25.get_scores(query_tokens), indices))
        pool = pool_union(raw_rank, context_rank)
        pools[case_id] = pool
        gold_units = resolved_gold_units(case, units)
        if gold_cohort(gold_units) != "all_specific":
            continue
        for gold in gold_units:
            rank = article_order.index(article_key(gold.norm_id)) + 1
            for method, order in (("raw_rrf", raw_rank), ("context_rrf", context_rank)):
                row = evaluation_row(gold, case, rank, method, order, order, chunks, units)
                row["union_pool_hit"] = any(is_match(gold, chunks[index], units) for index in pool)
                full_rows.append(row)
                if method == "raw_rrf":
                    ref = prior[(case_id, gold.norm_id)]
                    expected_reason = "rank_top20_miss" if ref["first_loss"] == "chunk_top20_miss" else ref["first_loss"]
                    if (row["selected_hit"] != ref["top_k_hit"]["20"]
                            or row["budget_hit"] != ref["budget_hit"]
                            or row["first_loss"] != expected_reason):
                        raise ValueError(f"raw RRF baseline mismatch: {case_id}/{gold.norm_id}")
    if len(full_rows) != 346 or set(pools) != {row["case_id"] for row in queries}:
        raise ValueError("incomplete context retrieval trace")
    return {"meta": meta, "full_rows": full_rows, "pools": pools, "ce_scores": {}, "ce_rows": {}}


def ce_order(scores: list[float], pool: list[int]) -> list[int]:
    if len(scores) != len(pool) or len(pool) != len(set(pool)) or any(not np.isfinite(score) for score in scores):
        raise ValueError("CE scores must cover unique, finite-scored candidates")
    by_index = dict(zip(pool, scores, strict=True))
    return sorted(pool, key=lambda index: (-by_index[index], index))


def score_case(args: argparse.Namespace, scorer: SentenceTransformerCrossEncoder,
               case_id: str, query: str, case: dict, article_order: list[str],
               pool: list[int], chunks: list[Chunk], contextual: list[Chunk],
               units: dict[str, NormUnit]) -> tuple[dict, list[dict]]:
    if not 1 <= len(pool) <= 2 * POOL_K:
        raise ValueError("invalid CE pool size")
    if any(article_key(chunks[index].norm_ids[0]) not in article_order[:10] for index in pool):
        raise ValueError("CE pool contains chunk outside fixed article top-10")
    token_overflow: dict[str, int] = {}
    latency: dict[str, float] = {}
    scores_by_arm: dict[str, list[float]] = {}
    rows: list[dict] = []
    gold_units = resolved_gold_units(case, units)
    if gold_cohort(gold_units) != "all_specific":
        raise ValueError("CE pilot must contain only fully specific cases")
    for arm, source in (("raw", chunks), ("context", contextual)):
        texts = [source[index].text for index in pool]
        encoded = scorer.model.tokenizer([query] * len(pool), texts, add_special_tokens=True,
                                         truncation=False, padding=False)
        token_overflow[arm] = sum(len(ids) > CE_MAX_LENGTH for ids in encoded["input_ids"])
        start = time.perf_counter()
        scores = scorer.score(query, [source[index] for index in pool])
        latency[arm] = (time.perf_counter() - start) * 1000
        order = ce_order(scores, pool)
        scores_by_arm[arm] = scores
        for gold in gold_units:
            rank = article_order.index(article_key(gold.norm_id)) + 1
            rows.append(evaluation_row(gold, case, rank, f"ce_{arm}", order, pool, chunks, units))
    return {"pool_chunk_ids": [chunks[index].chunk_id for index in pool],
            "scores": scores_by_arm, "latency_ms": latency, "token_overflow_pairs": token_overflow}, rows


def metric(rows: list[dict]) -> dict:
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    return {
        "labels": len(rows), "cases": len(by_case),
        "candidate": sum(row.get("union_pool_hit", row["candidate_hit"]) for row in rows),
        "selected": sum(row["selected_hit"] for row in rows),
        "budget": sum(row["budget_hit"] for row in rows),
        "strict": sum(row["strict_budget_hit"] for row in rows),
        "cases_all": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
        "mean_span": statistics.mean(row["span_coverage_budget"] for row in rows),
        "losses": dict(sorted(Counter(row["first_loss"] for row in rows).items())),
    }


def render_report(state: dict) -> str:
    meta = state["meta"]
    full = state["full_rows"]
    pilot_ids_set = set(meta["pilot_ids"])
    pilot = [row for row in full if row["case_id"] in pilot_ids_set]
    for case_id in meta["pilot_ids"]:
        pilot.extend(state["ce_rows"][case_id])
    full_by_method = {method: metric([row for row in full if row["method"] == method]) for method in FULL_METHODS}
    pilot_by_method = {method: metric([row for row in pilot if row["method"] == method]) for method in PILOT_METHODS}
    if any(item["labels"] != 173 or item["cases"] != 130 for item in full_by_method.values()):
        raise ValueError("full dev cohort changed")
    if len({item["labels"] for item in pilot_by_method.values()}) != 1 or any(item["cases"] != PILOT_CASES for item in pilot_by_method.values()):
        raise ValueError("CE pilot cohort mismatch")
    reference = {(row["case_id"], row["gold_norm_id"]): row for row in pilot if row["method"] == "raw_rrf"}
    lines = [
        "# Контекст чанка и reranker · dev", "",
        "Статьи: фиксированный top-10 `verbatim_facet_dense` / `rrf_summary_dense_bm25`. "
        "Корпус: исправленные структурные `m700`-чанки. Запрос: `argument_claim`. "
        "Исходный текст нормы и лимит 20 чанков / 3000 токенов неизменны. "
        "Контекст используется только для оценки релевантности: заголовок статьи, номер части/пункта "
        "и до 300 исходных символов вводной части родительской части. Gold не участвует в выборе кандидатов. "
        "Holdout и рабочий pipeline не затронуты.", "",
        "## Полные 139 dev-кейсов: контекст в BM25 + dense RRF", "",
        "Основная метрика: 130 полностью размеченных кейсов, 173 gold-нормы. "
        "Dense векторы и порядок статей прежние; меняется только индекс BM25 по тексту с контекстом.", "",
        "| Ранжирование | Норм @20 | Норм в бюджете | Все нормы в бюджете | Строгий ID | Покрытие gold-текста |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in FULL_METHODS:
        item = full_by_method[method]
        lines.append(f"| `{method}` | {item['selected']}/173 | {item['budget']}/173 | "
                     f"{item['cases_all']}/130 | {item['strict']}/173 | {item['mean_span']:.3f} |")
    lines += ["", "Исходный RRF сверен по каждому gold-указанию с замороженным trace. "
              "Указания только на статью исключены из метрики точной нормы.", "",
              "## Пилот CE на 30 заранее выбранных dev-группах", "",
              f"Выборка задана SHA-256 от `{SAMPLE_SEED}` + group/case ID среди 130 точных кейсов, "
              "один кейс на группу. Это описательный пилот, не полная оценка 139 кейсов. "
              f"Кандидаты: объединение первых {POOL_K} чанков raw RRF и первых {POOL_K} "
              "чанков contextual RRF, максимум 200 на запрос. CE получает один и тот же пул "
              "и запрос в обоих вариантах; `ce_raw` видит исходный текст, `ce_context` — текст с контекстом. "
              "В бюджет попадают только исходные тексты норм.", "",
              "| Ранжирование | Норм в пуле | Норм @20 | Норм в бюджете | Все нормы в бюджете | + / − к raw RRF |",
              "|---|---:|---:|---:|---:|---:|",
    ]
    for method in PILOT_METHODS:
        item = pilot_by_method[method]
        rows = [row for row in pilot if row["method"] == method]
        rescued = sum(row["budget_hit"] and not reference[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in rows)
        harmed = sum(not row["budget_hit"] and reference[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in rows)
        lines.append(f"| `{method}` | {item['candidate']}/{item['labels']} | {item['selected']}/{item['labels']} | "
                     f"{item['budget']}/{item['labels']} | {item['cases_all']}/{PILOT_CASES} | "
                     f"+{rescued} / -{harmed} |")
    ce_values = [state["ce_scores"][case_id] for case_id in meta["pilot_ids"]]
    raw_ce = {(row["case_id"], row["gold_norm_id"]): row for row in pilot if row["method"] == "ce_raw"}
    context_ce = [row for row in pilot if row["method"] == "ce_context"]
    context_ce_rescued = sum(row["budget_hit"] and not raw_ce[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                             for row in context_ce)
    context_ce_harmed = sum(not row["budget_hit"] and raw_ce[(row["case_id"], row["gold_norm_id"])]["budget_hit"]
                            for row in context_ce)
    pool_sizes = [len(value["pool_chunk_ids"]) for value in ce_values]
    lines += ["", "CE модель: `" + CE_MODEL_ID + "`, FP32, max_length=768. "
              f"Пул на кейс: {min(pool_sizes)}–{max(pool_sizes)} чанков, в среднем {statistics.mean(pool_sizes):.1f}. "
              f"Медиана времени на кейс: raw {statistics.median(value['latency_ms']['raw'] for value in ce_values)/1000:.1f} с, "
              f"context {statistics.median(value['latency_ms']['context'] for value in ce_values)/1000:.1f} с "
              "(только CE, CPU). Пар длиннее лимита: "
              f"raw {sum(value['token_overflow_pairs']['raw'] for value in ce_values)}/"
              f"{sum(len(value['pool_chunk_ids']) for value in ce_values)}, "
              f"context {sum(value['token_overflow_pairs']['context'] for value in ce_values)}/"
              f"{sum(len(value['pool_chunk_ids']) for value in ce_values)}.", "",
              f"Парное сравнение `ce_context` с `ce_raw`: +{context_ce_rescued} / -{context_ce_harmed} gold-норм "
              f"в бюджете. Строгий ID: {pilot_by_method['ce_raw']['strict']}/40 у `ce_raw` "
              f"и {pilot_by_method['ce_context']['strict']}/40 у `ce_context`.", "",
              "| Первая причина потери в пилоте | `ce_raw` | `ce_context` |",
              "|---|---:|---:|",
              f"| Статья вне top-10 | {pilot_by_method['ce_raw']['losses'].get('article_top10_miss', 0)} | "
              f"{pilot_by_method['ce_context']['losses'].get('article_top10_miss', 0)} |",
              f"| Нормы нет в пуле кандидатов | {pilot_by_method['ce_raw']['losses'].get('candidate_pool_miss', 0)} | "
              f"{pilot_by_method['ce_context']['losses'].get('candidate_pool_miss', 0)} |",
              f"| Норма ниже top-20 | {pilot_by_method['ce_raw']['losses'].get('rank_top20_miss', 0)} | "
              f"{pilot_by_method['ce_context']['losses'].get('rank_top20_miss', 0)} |",
              f"| Не вошла в 3000 токенов | {pilot_by_method['ce_raw']['losses'].get('budget_miss', 0)} | "
              f"{pilot_by_method['ce_context']['losses'].get('budget_miss', 0)} |",
              f"| Найдена | {pilot_by_method['ce_raw']['losses'].get('found', 0)} | "
              f"{pilot_by_method['ce_context']['losses'].get('found', 0)} |", "",
              "## Вывод и воспроизведение", "",
              "Контекстный BM25 ухудшил полную dev-метрику на 6 gold-норм в бюджете "
              "(55 против 61). В пилоте обе версии CE уступили исходному RRF; контекстный CE "
              "нашёл на одну норму меньше, чем CE по исходному тексту, при одинаковом пуле. "
              "По этим данным не стоит подключать проверенные варианты в рабочий retrieval. "
              "Главный предел пилота — пул кандидатов: 14 из 40 норм отсутствуют уже в нём; "
              "ещё 13–14 норм CE не поднял в top-20. Следующий эксперимент стоит направить на "
              "отбор кандидатов глубже внутри найденной статьи и проверять его на полном dev. "
              "Вывод относится только к этой CE-модели, способу добавления контекста и 30-кейсовому пилоту.", "",
              "```bash", ".venv/bin/python scripts/eval_contextual_chunk_rerank.py",
              ".venv/bin/python scripts/eval_contextual_chunk_rerank.py --report-only", "```", "",
              "Покейсовые результаты и CE scores: gitignored `data/analysis/contextual_chunk_rerank_k100_edge_dev.json`. "
              "Хеши фиксированных входов:", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- `prior_trace`: `{meta['prior_trace_sha256']}`",
              f"- `context_fingerprint`: `{meta['context_fingerprint']}`",
              f"- `ce_model_sha256`: `{meta['ce_model_sha256']}`", ""]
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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prior-trace", type=Path, default=ANALYSIS / "exact_norm_funnel_dev.jsonl")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "contextual_chunk_rerank_k100_edge_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/contextual_chunk_rerank_dev.md")
    parser.add_argument("--max-ce-cases", type=int, default=None, help="Score only this many pilot cases, then resume later")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(ANALYSIS.resolve()):
        raise ValueError("case-level trace must stay in gitignored data/analysis")
    if args.batch_size <= 0 or args.max_ce_cases is not None and not 1 <= args.max_ce_cases <= PILOT_CASES:
        raise ValueError("invalid batch size or pilot limit")
    meta, queries, article_trace, chunks, contextual, units = prepare(args)
    if args.out.exists():
        state = json.loads(args.out.read_text(encoding="utf-8"))
        if state["meta"] != meta:
            raise ValueError("cached experiment fingerprint differs")
    elif args.report_only:
        raise FileNotFoundError("no completed local experiment trace")
    else:
        state = make_full_state(args, meta, queries, article_trace, chunks, contextual, units)
        atomic_json(args.out, state)
    if not args.report_only:
        cases = {case["case_id"]: case for case in read_jsonl(args.combined_cases) if case["split"] == "dev"}
        queries_by_id = {row["case_id"]: row for row in queries}
        needed = meta["pilot_ids"][:args.max_ce_cases] if args.max_ce_cases is not None else meta["pilot_ids"]
        scorer = None
        for case_id in needed:
            if case_id in state["ce_rows"]:
                continue
            if scorer is None:
                scorer = SentenceTransformerCrossEncoder(str(args.ce_model), max_length=CE_MAX_LENGTH, batch_size=args.batch_size)
                if any(str(parameter.dtype) != "torch.float32" for parameter in scorer.model.model.parameters()):
                    raise ValueError("cross-encoder is not FP32")
            order = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
            scores, rows = score_case(args, scorer, case_id, queries_by_id[case_id]["blind_query"],
                                      cases[case_id], order, state["pools"][case_id], chunks, contextual, units)
            state["ce_scores"][case_id] = scores
            state["ce_rows"][case_id] = rows
            atomic_json(args.out, state)
            print(f"CE scored {len(state['ce_rows'])}/{PILOT_CASES}: {case_id}", flush=True)
    if len(state["ce_rows"]) == PILOT_CASES:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_report(state), encoding="utf-8")
        print(f"wrote {args.report}")
    else:
        print(f"pilot incomplete: {len(state['ce_rows'])}/{PILOT_CASES} cases; resume the same command")


if __name__ == "__main__":
    main()
