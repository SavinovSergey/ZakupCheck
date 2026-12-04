#!/usr/bin/env python3
"""Resumable article-first experiment on verified raw/blind complaint queries."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import active_articles, card_chunks, cards_fingerprint, deterministic_card, summary_cards  # noqa: E402
from index.article_condition import article_metrics, candidate_articles, rank_card_scores, representation_fusion, source_fusion  # noqa: E402
from index.bm25 import Bm25Index, load_chunks, tokenize  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX, FrozenArticleRetriever  # noqa: E402
from index.rerank import SentenceTransformerCrossEncoder  # noqa: E402

ANALYSIS = ROOT / "data/analysis"
EDITION = ROOT / "data/law/2026-08-04"
CE_MODEL = "qilowoq/bge-reranker-v2-m3-en-ru"
SEED = 20261008
METHODS = ("dense", "bm25", "rrf", "rerank_pool", "rerank_all", "chunk_baseline")
QUERY_VERSION = "article-condition-word-boundaries-v6"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_cards(edition_dir: Path, summaries_path: Path) -> dict[str, list]:
    units = active_articles(edition_dir / "norm_units.jsonl")
    if len(units) != 84:
        raise ValueError(f"expected 84 active articles, found {len(units)}")
    payloads = {row["norm_id"]: row for row in read_jsonl(summaries_path)}
    if set(payloads) != {unit.norm_id for unit in units}:
        raise ValueError("summary coverage does not match current edition")
    return {"structural": [deterministic_card(unit) for unit in units],
            "summary": [card for unit in units for card in summary_cards(unit, payloads[unit.norm_id])]}


def eligible_rows(path: Path, split: str) -> list[dict]:
    rows = read_jsonl(path)
    expected = {"dev": 139, "holdout": 50}[split]
    selected = [row for row in rows if row["split"] == split]
    if len(selected) != expected or len({row["case_id"] for row in selected}) != expected:
        raise ValueError("split size or IDs changed")
    if any(row["status"] not in {"verified_original", "verified_anchor", "verified_manual",
                                  "source_verified_span"} for row in selected):
        pending = [row["case_id"] for row in selected if row["status"] == "needs_manual_review"]
        raise ValueError(f"{len(pending)} complaint arguments still need review; see local query audit")
    if len({row["case_group_id"] for row in selected}) < 1:
        raise ValueError("missing case groups")
    return sorted(selected, key=lambda row: row["case_id"])


def fingerprint(rows: list[dict], cards: dict[str, list], edition_dir: Path) -> dict:
    return {"query_version": QUERY_VERSION,
            "query_sha256": hashlib.sha256(json.dumps(
        [(row["case_id"], row["source"]["source_sha256"], row["raw_query"], row["blind_query"])
         for row in rows], ensure_ascii=False).encode()).hexdigest(),
            "corpus_sha256": hashlib.sha256((edition_dir / "norm_units.jsonl").read_bytes()).hexdigest(),
            "cards": {kind: cards_fingerprint(items) for kind, items in cards.items()},
            "dense_model": DENSE_MODEL, "ce_model": CE_MODEL, "ce_precision": "fp32", "ce_max_length": 512}


def load_dev_lock(path: Path) -> dict:
    if not path.is_file():
        raise ValueError("holdout is locked until the complete dev report exists")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("split") != "dev" or lock.get("winner") not in {"dense", "bm25", "rrf", "rerank_pool"}:
        raise ValueError("dev report has no frozen eligible winner")
    return lock


def prepare(args: argparse.Namespace) -> None:
    rows = eligible_rows(args.queries, args.split)
    cards = load_cards(args.edition_dir, args.summaries)
    fingerprints = fingerprint(rows, cards, args.edition_dir)
    if args.split == "holdout":
        lock = load_dev_lock(args.dev_report)
        for key in ("corpus_sha256", "cards", "dense_model", "ce_model", "ce_precision", "ce_max_length"):
            if lock["fingerprint"][key] != fingerprints[key]:
                raise ValueError(f"holdout configuration differs from frozen dev: {key}")
        if lock["ce_batch_size"] != args.batch_size:
            raise ValueError("holdout batch size differs from frozen dev")
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    card_vectors = {kind: normalize(encoder.encode([card.text for card in items], prefix=""))
                    for kind, items in cards.items()}
    bm25 = {kind: Bm25Index(card_chunks(items, rows[0]["edition_id"])) for kind, items in cards.items()}
    state = {"version": 1, "split": args.split, "fingerprint": fingerprints, "rows": {}}
    if args.state.exists():
        state = json.loads(args.state.read_text(encoding="utf-8"))
        if state["fingerprint"] != fingerprints or state["split"] != args.split:
            raise ValueError("stale prepare cache")
    for row in rows:
        for variant in ("blind", "raw"):
            key = f"{row['case_id']}:{variant}"
            if key in state["rows"]:
                continue
            query = row[f"{variant}_query"]
            started = time.perf_counter()
            vector = normalize(encoder.encode([query], prefix=DENSE_QUERY_PREFIX))[0]
            query_ms = (time.perf_counter() - started) * 1000
            rankings, timings = {}, {}
            for kind, items in cards.items():
                begin = time.perf_counter()
                scores = card_vectors[kind] @ vector
                rankings[f"{kind}.dense"] = rank_card_scores(items, scores)
                timings[f"{kind}.dense"] = (time.perf_counter() - begin) * 1000
                begin = time.perf_counter()
                scores = bm25[kind]._bm25.get_scores(tokenize(query))
                rankings[f"{kind}.bm25"] = rank_card_scores(items, scores)
                timings[f"{kind}.bm25"] = (time.perf_counter() - begin) * 1000
            dense = representation_fusion(rankings["structural.dense"], rankings["summary.dense"])
            lexical = representation_fusion(rankings["structural.bm25"], rankings["summary.bm25"])
            pool = candidate_articles(dense, lexical)
            rankings.update({"dense": dense, "bm25": lexical, "rrf": source_fusion(dense, lexical)})
            state["rows"][key] = {"query": query, "rankings": rankings, "pool": pool,
                                  "timings_ms": {**timings, "dense_query": query_ms}}
            atomic_json(args.state, state)
        print(f"prepared {row['case_id']}", flush=True)


def score_ce(args: argparse.Namespace) -> None:
    rows = eligible_rows(args.queries, args.split)
    work_rows = rows
    if args.max_cases:
        if args.split != "dev":
            raise ValueError("partial CE runs are only allowed on dev")
        work_rows = rows[:args.max_cases]
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.state.read_text(encoding="utf-8"))
    if state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("prepare state changed")
    locked_winner = None
    if args.split == "holdout":
        if not args.include_baseline:
            raise ValueError("holdout must compare the frozen winner with chunk baseline")
        lock = load_dev_lock(args.dev_report)
        if lock["ce_batch_size"] != args.batch_size:
            raise ValueError("holdout batch size changed")
        locked_winner = lock["winner"]
    scores = {"fingerprint": state["fingerprint"], "split": args.split,
              "batch_size": args.batch_size, "rows": {}}
    if args.ce_cache.exists():
        scores = json.loads(args.ce_cache.read_text(encoding="utf-8"))
        if (scores["fingerprint"] != state["fingerprint"] or scores["split"] != args.split
                or scores.get("batch_size") != args.batch_size):
            raise ValueError("stale CE cache")
    scorer = SentenceTransformerCrossEncoder(str(args.ce_model), max_length=512, batch_size=args.batch_size)
    if any(str(parameter.dtype) != "torch.float32" for parameter in scorer.model.model.parameters()):
        raise ValueError("cross-encoder weights are not FP32")
    chunks = {kind: card_chunks(items, rows[0]["edition_id"]) for kind, items in cards.items()}
    baseline = None
    if args.include_baseline:
        chunks700 = load_chunks(args.edition_dir / "chunks_structural_m700.jsonl")
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        dense = DenseIndex.load_cached(chunks700, encoder, cache_dir=args.edition_dir / "dense",
                                      model_name=DENSE_MODEL, max_chunk=700)
        if dense is None:
            raise FileNotFoundError("baseline m700 dense cache missing")
        baseline = FrozenArticleRetriever(dense, Bm25Index(load_chunks(args.edition_dir / "chunks_structural_m1500.jsonl")),
                                          Bm25Index(chunks700), scorer, chunks700=chunks700)
    for row in work_rows:
        for variant in ("blind", "raw"):
            key = f"{row['case_id']}:{variant}"
            current = scores["rows"].setdefault(key, {})
            prepared = state["rows"][key]
            query = prepared["query"]
            pool = set(prepared["pool"])
            if not current:
                required = ({"chunk_baseline", "rerank_pool"} if locked_winner == "rerank_pool"
                            else {"chunk_baseline"} if args.split == "holdout"
                            else {"rerank_all", "chunk_baseline"} if args.include_baseline
                            else {"rerank_all"})
                duplicate = next((previous for previous, value in scores["rows"].items()
                                  if previous != key and required.issubset(value) and "ce_pairs_over_limit" in value
                                  and state["rows"][previous]["query"] == query
                                  and state["rows"][previous]["pool"] == prepared["pool"]), None)
                if duplicate:
                    current.update(copy.deepcopy(scores["rows"][duplicate]))
                    current["reused_from"] = duplicate
                    atomic_json(args.ce_cache, scores)
                    print(f"reused {key} from {duplicate}", flush=True)
                    continue
            if "ce_pairs_over_limit" not in current:
                tokenizer = scorer.model.tokenizer
                count = 0
                for kind, items in cards.items():
                    for start_index in range(0, len(items), 32):
                        texts = [card.text for card in items[start_index:start_index + 32]]
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", message="Token indices sequence length")
                            encoded = tokenizer([query] * len(texts), texts, truncation=False,
                                                add_special_tokens=True, padding=False)
                        count += sum(len(ids) > 512 for ids in encoded["input_ids"])
                current["ce_pairs_over_limit"] = count
                atomic_json(args.ce_cache, scores)
            if (args.split == "dev" or locked_winner == "rerank_pool") and "rerank_pool" not in current:
                ranked, latency = {}, 0.0
                for kind, items in cards.items():
                    selected = [i for i, card in enumerate(items) if card.article_id in pool]
                    start = time.perf_counter()
                    values = scorer.score(query, [chunks[kind][i] for i in selected])
                    latency += (time.perf_counter() - start) * 1000
                    ranked[kind] = rank_card_scores([items[i] for i in selected], values)
                    current[f"{kind}_pool_scores"] = dict(zip((items[i].card_id for i in selected), values, strict=True))
                current["rerank_pool"] = representation_fusion(ranked["structural"], ranked["summary"])
                current["pool_ms"] = latency
                atomic_json(args.ce_cache, scores)
            if args.split == "dev" and "rerank_all" not in current:
                ranked, latency = {}, 0.0
                for kind, items in cards.items():
                    remaining = [i for i, card in enumerate(items) if card.article_id not in pool]
                    start = time.perf_counter()
                    values = scorer.score(query, [chunks[kind][i] for i in remaining])
                    latency += (time.perf_counter() - start) * 1000
                    by_id = {**current[f"{kind}_pool_scores"],
                             **dict(zip((items[i].card_id for i in remaining), values, strict=True))}
                    ranked[kind] = rank_card_scores(items, [by_id[card.card_id] for card in items])
                current["rerank_all"] = representation_fusion(ranked["structural"], ranked["summary"])
                current["all_ms"] = current["pool_ms"] + latency
                atomic_json(args.ce_cache, scores)
            if baseline is not None and "chunk_baseline" not in current:
                start = time.perf_counter()
                current["chunk_baseline"] = baseline.retrieve(query).article_ids
                current["baseline_ms"] = (time.perf_counter() - start) * 1000
                atomic_json(args.ce_cache, scores)
            print(f"scored {key}", flush=True)


def latency(item: dict, method: str) -> float:
    times = item["timings_ms"]
    dense = times["dense_query"] + times["structural.dense"] + times["summary.dense"]
    bm25 = times["structural.bm25"] + times["summary.bm25"]
    if method == "dense":
        return dense
    if method == "bm25":
        return bm25
    if method == "rrf":
        return dense + bm25
    if method in {"rerank_pool", "rerank_all"}:
        return dense + bm25 + times[method]
    return times["chunk_baseline"]


def ci(baseline: list[dict], candidate: list[dict], groups: list[str]) -> dict[str, dict]:
    return {metric: vars(paired_group_bootstrap(
        [item[metric] for item in baseline], [item[metric] for item in candidate], groups,
        samples=10_000, seed=SEED)) for metric in ("hit", "recall", "ndcg")}


def markdown_summary(summary: dict) -> str:
    split = summary["split"]
    lines = ["# Поиск статьи по доводу и оспариваемому условию", "",
             f"Набор: `{split}`, {summary['n_cases']} кейсов. Выбор производится только по dev/blind; "
             "holdout не используется для настройки. В выдаче 10 разных статей.", "",
             "## Основные результаты", "",
             "| Запрос | Метод | Hit@10 | Recall@10 | NDCG@10 | p50 / p95, с |", "|---|---|---:|---:|---:|---:|"]
    for variant in ("blind", "raw"):
        for method in summary["active_methods"]:
            value = summary["methods"][variant][method]
            lines.append(f"| {variant} | {method} | {value['hit_count']}/{value['n']} "
                         f"({value['hit']:.3f}) | {value['recall']:.3f} | {value['ndcg']:.3f} | "
                         f"{value['latency_p50_ms']/1000:.2f} / {value['latency_p95_ms']/1000:.2f} |")
    if summary.get("winner") and split == "dev":
        lines += ["", f"Победитель dev/blind: **{summary['winner']}**. Цель Hit@10 ≥ 0.90: "
                  + ("достигнута." if summary["methods"]["blind"][summary["winner"]]["hit"] >= .9
                     else "не достигнута."), ""]
        lines += ["Разница победителя с чанковым baseline на dev/blind "
                  "(парный 95% group bootstrap):", ""]
        for metric in ("hit", "recall", "ndcg"):
            value = summary["vs_chunk_baseline"][summary["winner"]][metric]
            lines.append(f"- {metric}: {value['mean_delta']:+.3f} "
                         f"[{value['low']:+.3f}; {value['high']:+.3f}].")
        lines.append("")
    elif summary.get("winner"):
        lines += ["", f"На holdout применён зафиксированный на dev вариант **{summary['winner']}**; "
                  "параметры по holdout не подбирались.", ""]
        lines += ["Разница с чанковым baseline на holdout/blind "
                  "(парный 95% group bootstrap):", ""]
        for metric in ("hit", "recall", "ndcg"):
            value = summary["vs_chunk_baseline"][summary["winner"]][metric]
            lines.append(f"- {metric}: {value['mean_delta']:+.3f} "
                         f"[{value['low']:+.3f}; {value['high']:+.3f}].")
        lines.append("")
    if split == "dev":
        lines += ["## Представления по отдельности", "",
              "| Запрос | Метод | Карточки Hit@10 | Сводки Hit@10 | Объединение Hit@10 |",
              "|---|---|---:|---:|---:|"]
        for variant in ("blind", "raw"):
            for method in ("dense", "bm25", "ce"):
                v = summary["ablations"][variant][method]
                lines.append(f"| {variant} | {method} | {v['structural']['hit_count']}/{v['structural']['n']} | "
                             f"{v['summary']['hit_count']}/{v['summary']['n']} | "
                             f"{summary['methods'][variant][('rerank_pool' if method == 'ce' else method)]['hit_count']}/{summary['n_cases']} |")
        lines += ["", "## Парные сравнения на dev/blind", "",
                  "Все пары четырёх основных стратегий; разность Hit@10, "
                  "95% group bootstrap по `case_group_id`:", ""]
        for pair, metrics in summary["method_deltas"].items():
            value = metrics["hit"]
            lines.append(f"- {pair}: {value['mean_delta']:+.3f} "
                         f"[{value['low']:+.3f}; {value['high']:+.3f}].")
        value = summary["vs_rrf"]["rerank_all"]["hit"]
        lines.append(f"- Контроль CE всех 84 − RRF: {value['mean_delta']:+.3f} "
                     f"[{value['low']:+.3f}; {value['high']:+.3f}].")
        misses = summary["error_categories"]
        lines += ["", "## Где теряются gold-статьи", "",
                  f"В пуле top-50+top-50 нет ни одной gold-статьи: {misses['pool_absent']} кейсов; "
                  f"gold есть в пуле, но CE не выводит её в top-10: {misses['pool_present_ce_miss']}; "
                  f"gold есть в пуле, но RRF не выводит её в top-10: {misses['pool_present_rrf_miss']}.",
                  f"Контроль CE по всем 84 статьям восстанавливает "
                  f"{misses['all84_recovers_pool_ce_miss']} промахов CE по пулу, "
                  f"но теряет {misses['all84_loses_pool_ce_hit']} его попаданий. "
                  "Покейсовые рейтинги и источники ошибок остаются только локально.", ""]
    lines += ["## Покрытие и ограничение запроса", "",
              f"Пул dense/BM25 top-50: {summary['pool']['size_mean']:.1f} статьи в среднем "
              f"(min {summary['pool']['size_min']}, max {summary['pool']['size_max']}); "
              f"средний recall gold в пуле {summary['pool']['gold_recall_mean']:.3f}.",
              f"Усечены {summary['truncated']['blind']} blind и {summary['truncated']['raw']} raw запросов.", "",
              f"CE-пар сверх лимита 512 токенов: {summary['ce_pairs_over_limit']['blind']} blind и "
              f"{summary['ce_pairs_over_limit']['raw']} raw; модель применяет усечение токенизатором.", "",
              "## Влияние явной ссылки", "",
              "Группы определены по raw-доводу, не передаются поиску. "
              f"Смешанные ссылки (gold и другая статья): {summary['mixed_refs_count']} кейсов. "
              "Для малых групп результаты описательные.", "",
              "Парная разница raw−blind на всех кейсах (95% group bootstrap):", ""]
    for method in summary["active_methods"]:
        value = summary["raw_minus_blind"][method]["hit"]
        lines.append(f"- {method}: {value['mean_delta']:+.3f} "
                     f"[{value['low']:+.3f}; {value['high']:+.3f}].")
    lines += ["", "| Группа | n | Метод | blind Hit@10 | raw Hit@10 | Δ raw−blind, 95% CI |",
              "|---|---:|---|---:|---:|---:|"]
    for group in ("none", "correct", "wrong"):
        if not summary["citation_groups"][group]:
            continue
        for method in summary["active_methods"]:
            value = summary["citation_groups"][group][method]
            interval = value["hit_delta_ci"]
            lines.append(f"| {group} | {value['n']} | {method} | {value['blind_hit']:.3f} | "
                         f"{value['raw_hit']:.3f} | {interval['mean_delta']:+.3f} "
                         f"[{interval['low']:+.3f}; {interval['high']:+.3f}] |")
    lines += ["", "Карточки и сводки служат только поисковыми представлениями; юридическое доказательство "
              "должно опираться на исходный текст нормы. Подробные запросы, ранги и trace остаются локально "
              "в `data/analysis/`.",
              f"SHA-256 корпуса: `{summary['fingerprint']['corpus_sha256']}`; "
              f"хеши карточек: `{summary['fingerprint']['cards']['structural']}` / "
              f"`{summary['fingerprint']['cards']['summary']}`; "
              f"версия запросов: `{summary['fingerprint']['query_version']}`.",
              f"Идентичные запросы переиспользовали {summary['reused_scores']} наборов CE-оценок; "
              "для них в latency показано время исходного измерения, а не отдельный повторный вызов.", ""]
    return "\n".join(lines)


def quick_report(args: argparse.Namespace) -> None:
    """Publish cheap-method dev results without pretending CE is complete."""
    if args.split != "dev":
        raise ValueError("quick report is dev-only")
    rows = eligible_rows(args.queries, "dev")
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.state.read_text(encoding="utf-8"))
    if state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("stale cheap-ranking state")
    lines = ["# Поиск статьи по доводу и оспариваемому условию — промежуточный dev-прогон", "",
             "Это **не итоговый выбор**: FP32 реранкинг и зафиксированный чанковый baseline ещё не "
             "завершены, holdout не открывался.", "",
             "Корпус: 84 действующие статьи. Выдача: 10 разных статей. "
             "139 dev-кейсов, единый шаблон довод + оспариваемое условие.", "",
             f"Редакция `44FZ:2026-08-04`, SHA-256 корпуса: `{state['fingerprint']['corpus_sha256']}`. "
             f"Версия запроса: `{QUERY_VERSION}`. Dense: `{DENSE_MODEL}`; "
             f"FP32 reranker для следующей стадии: `{CE_MODEL}`.", "",
             "Происхождение дословных доводов на всём наборе 189: 29 исходных проверенных span, "
             "132 проверенных якоря новых жалоб и 28 дополнительно локализованных вручную. "
             "Тексты и локаторы остаются только в gitignored `data/analysis/`.", "",
             "| Запрос | Метод | Hit@10 | Recall@10 | NDCG@10 | p50 / p95, мс |",
             "|---|---|---:|---:|---:|---:|"]
    summary = {}
    for variant in ("blind", "raw"):
        summary[variant] = {}
        for method in ("structural.dense", "summary.dense", "dense", "structural.bm25", "summary.bm25", "bm25", "rrf"):
            values = [article_metrics(row["gold_articles"], state["rows"][f"{row['case_id']}:{variant}"]["rankings"][method])
                      for row in rows]
            result = {"hit_count": int(sum(value["hit"] for value in values)),
                      **{metric: statistics.mean(value[metric] for value in values)
                         for metric in ("hit", "recall", "ndcg")}}
            summary[variant][method] = result
            times = []
            for row in rows:
                t = state["rows"][f"{row['case_id']}:{variant}"]["timings_ms"]
                dense_ms = t["dense_query"] + t["structural.dense"] + t["summary.dense"]
                bm25_ms = t["structural.bm25"] + t["summary.bm25"]
                times.append(t[method] if "." in method else
                             dense_ms if method == "dense" else bm25_ms if method == "bm25" else dense_ms + bm25_ms)
            lines.append(f"| {variant} | {method} | {result['hit_count']}/139 ({result['hit']:.3f}) | "
                         f"{result['recall']:.3f} | {result['ndcg']:.3f} | "
                         f"{statistics.median(times):.1f} / {np.percentile(times, 95):.1f} |")
    lines += ["", "Для строк `structural.dense` и `summary.dense` показано только время "
              "скоринга готового вектора; полная задержка кодирования запроса учтена в `dense` и `rrf`.",
              "", "Парные разности Hit@10 на dev/blind "
              "(group bootstrap по `case_group_id`, seed 20261008):", ""]
    for base_method in ("dense", "bm25"):
        base = [article_metrics(row["gold_articles"], state["rows"][f"{row['case_id']}:blind"]["rankings"][base_method])
                for row in rows]
        fused = [article_metrics(row["gold_articles"], state["rows"][f"{row['case_id']}:blind"]["rankings"]["rrf"])
                 for row in rows]
        interval = ci(base, fused, [row["case_group_id"] for row in rows])["hit"]
        lines.append(f"- RRF − {base_method}: {interval['mean_delta']:+.3f}, "
                     f"95% CI [{interval['low']:+.3f}; {interval['high']:+.3f}].")
    lines += ["", "Парная разница raw−blind Hit@10 на всех 139 dev-кейсах:", ""]
    for method in ("dense", "bm25", "rrf"):
        base = [article_metrics(row["gold_articles"], state["rows"][f"{row['case_id']}:blind"]["rankings"][method])
                for row in rows]
        other = [article_metrics(row["gold_articles"], state["rows"][f"{row['case_id']}:raw"]["rankings"][method])
                 for row in rows]
        interval = ci(base, other, [row["case_group_id"] for row in rows])["hit"]
        lines.append(f"- {method}: {interval['mean_delta']:+.3f}, "
                     f"95% CI [{interval['low']:+.3f}; {interval['high']:+.3f}].")
    lines += ["", "## Исследовательская абляция: summary.dense + bm25", "",
              "Прямой article-level RRF (`k=30`, веса `1:1`) полного рейтинга dense по "
              "сводкам с рейтингом `bm25` (последний уже объединяет структурные карточки "
              "и сводки). Это post-hoc гипотеза, выдвинутая после просмотра dev; она не "
              "входит в заранее зафиксированный выбор победителя и не проверялась на holdout.", "",
              "| Запрос | Метод | Hit@10 | Recall@10 | NDCG@10 |", "|---|---|---:|---:|---:|"]
    exploratory: dict[str, list[dict[str, float]]] = {}
    for variant in ("blind", "raw"):
        values = []
        for row in rows:
            rankings = state["rows"][f"{row['case_id']}:{variant}"]["rankings"]
            fused = source_fusion(rankings["summary.dense"], rankings["bm25"])
            values.append(article_metrics(row["gold_articles"], fused))
        exploratory[variant] = values
        lines.append(f"| {variant} | RRF(summary.dense, bm25) | "
                     f"{int(sum(item['hit'] for item in values))}/{len(values)} "
                     f"({statistics.mean(item['hit'] for item in values):.3f}) | "
                     f"{statistics.mean(item['recall'] for item in values):.3f} | "
                     f"{statistics.mean(item['ndcg'] for item in values):.3f} |")
    baseline = [article_metrics(row["gold_articles"], state["rows"][f"{row['case_id']}:blind"]["rankings"]["rrf"])
                for row in rows]
    intervals = ci(baseline, exploratory["blind"], [row["case_group_id"] for row in rows])
    lines += ["", "Разность с исходным RRF на dev/blind (парный group bootstrap): "
              + "; ".join(f"{metric} {intervals[metric]['mean_delta']:+.3f} "
                          f"[95% CI {intervals[metric]['low']:+.3f}; "
                          f"{intervals[metric]['high']:+.3f}]"
                          for metric in ("hit", "recall", "ndcg")) + ".", ""]
    lines += ["", "## Влияние ссылок в доводе", "",
              "Группы сформированы по исходному доводу; ссылки на другие законы исключаются "
              "контекстным фильтром и требуют финального выборочного аудита.", "",
              "| Группа | n | Метод | blind Hit@10 | raw Hit@10 | Δ raw−blind, 95% group CI |",
              "|---|---:|---|---:|---:|---:|"]
    for group in ("none", "correct", "wrong"):
        group_rows = [row for row in rows if row["citation_group"] == group]
        if not group_rows:
            continue
        for method in ("dense", "bm25", "rrf"):
            base = [article_metrics(row["gold_articles"], state["rows"][f"{row['case_id']}:blind"]["rankings"][method])
                    for row in group_rows]
            other = [article_metrics(row["gold_articles"], state["rows"][f"{row['case_id']}:raw"]["rankings"][method])
                     for row in group_rows]
            interval = ci(base, other, [row["case_group_id"] for row in group_rows])["hit"]
            lines.append(f"| {group} | {len(group_rows)} | {method} | "
                         f"{statistics.mean(value['hit'] for value in base):.3f} | "
                         f"{statistics.mean(value['hit'] for value in other):.3f} | "
                         f"{interval['mean_delta']:+.3f} [{interval['low']:+.3f}; {interval['high']:+.3f}] |")
    pool = [state["rows"][f"{row['case_id']}:blind"]["pool"] for row in rows]
    pool_hits = [article_metrics(row["gold_articles"], selected, len(selected))["hit"]
                 for row, selected in zip(rows, pool, strict=True)]
    lines += ["", f"Пул top-50 + top-50: в среднем {statistics.mean(map(len, pool)):.1f} статьи; "
              f"хотя бы одна gold-статья присутствует в {int(sum(pool_hits))}/139 кейсах. "
              "Это потолок candidate recall, не результат финального top-10.",
              f"Из {139 - summary['blind']['rrf']['hit_count']} промахов RRF "
              f"{int(sum(pool_hits)) - summary['blind']['rrf']['hit_count']} произошли при наличии "
              "gold-статьи в пуле; остальные — промах candidate generation.",
              f"Усечены {sum(row['blind_truncated'] for row in rows)} blind и "
              f"{sum(row['raw_truncated'] for row in rows)} raw запросов.", ""]
    if args.ce_cache.exists():
        smoke = json.loads(args.ce_cache.read_text(encoding="utf-8"))
        if smoke.get("fingerprint") == state["fingerprint"]:
            complete = [value for value in smoke["rows"].values()
                        if {"rerank_pool", "rerank_all", "chunk_baseline"}.issubset(value)]
            if complete and len(complete) < len(rows) * 2:
                lines += [f"FP32 smoke-run завершён для {len(complete)} из {len(rows) * 2} вариантов запросов; "
                          "этого недостаточно для выбора метода или оценивания CE на dev. "
                          f"Медианное время CE по всем 84 статьям в smoke-run — "
                          f"{statistics.median(item['all_ms'] for item in complete)/1000:.1f} с на запрос.", ""]
    lines += [
              "## Воспроизведение", "",
              "```bash", "python scripts/prepare_article_condition_queries.py",
              "python scripts/run_article_condition_eval.py prepare --split dev",
              "python scripts/run_article_condition_eval.py quick-report --split dev",
              "python scripts/run_article_condition_eval.py ce --split dev",
              "python scripts/run_article_condition_eval.py report --split dev",
              "# Только после фиксации победителя:",
              "python scripts/run_article_condition_eval.py prepare --split holdout",
              "python scripts/run_article_condition_eval.py ce --split holdout",
              "python scripts/run_article_condition_eval.py report --split holdout",
              "```", "",
              "Покейсовые запросы и рейтинги остаются в gitignored `data/analysis/`. "
              "Карточки и сводки не являются юридическим доказательством. "
              "Набор содержит только положительные кейсы; юридическая применимость текущей редакции "
              "на каждую дату извещения отдельно не доказана.", ""]
    (ROOT / "evals/reports/article_condition_retrieval.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"split": "dev", "n": len(rows), "cheap_methods": summary}, ensure_ascii=False, indent=2))


def report(args: argparse.Namespace) -> None:
    rows = eligible_rows(args.queries, args.split)
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.state.read_text(encoding="utf-8"))
    scores = json.loads(args.ce_cache.read_text(encoding="utf-8"))
    expected = fingerprint(rows, cards, args.edition_dir)
    if state["fingerprint"] != expected or scores["fingerprint"] != expected:
        raise ValueError("cache fingerprint mismatch")
    locked_winner = None
    if args.split == "holdout":
        lock = load_dev_lock(args.dev_report)
        if lock["ce_batch_size"] != args.batch_size:
            raise ValueError("holdout batch size differs from frozen dev")
        locked_winner = lock["winner"]
    active_methods = METHODS if args.split == "dev" else (locked_winner, "chunk_baseline")
    outcomes = []
    for row in rows:
        for variant in ("blind", "raw"):
            key = f"{row['case_id']}:{variant}"
            item, ce = state["rows"][key], scores["rows"][key]
            required = {"rerank_pool", "rerank_all", "chunk_baseline"} if args.split == "dev" else (
                {"rerank_pool", "chunk_baseline"} if locked_winner == "rerank_pool" else {"chunk_baseline"})
            if not required.issubset(ce) or "ce_pairs_over_limit" not in ce:
                raise ValueError(f"incomplete CE or baseline result: {key}")
            rankings = {**item["rankings"], **{method: ce[method] for method in required}}
            if "rerank_pool" in ce:
                pool_set = set(item["pool"])
                for kind in ("structural", "summary"):
                    selected_cards = [card for card in cards[kind] if card.article_id in pool_set]
                    values = [ce[f"{kind}_pool_scores"][card.card_id] for card in selected_cards]
                    rankings[f"{kind}.ce"] = rank_card_scores(selected_cards, values)
            outcomes.append({"case_id": row["case_id"], "case_group_id": row["case_group_id"],
                             "split": row["split"], "variant": variant, "citation_group": row["citation_group"],
                             "mixed_refs": row["mixed_refs"], "gold_articles": row["gold_articles"],
                             "pool_size": len(item["pool"]), "pool_gold_recall": article_metrics(
                                 row["gold_articles"], item["pool"], k=len(item["pool"]))["recall"],
                             "truncated": row[f"{variant}_truncated"],
                             "ce_pairs_over_limit": ce["ce_pairs_over_limit"],
                             "reused_score_from": ce.get("reused_from"), "rankings": rankings,
                             "timings_ms": {**item["timings_ms"], **{
                                 method: ce[timing] for method, timing in (
                                     ("rerank_pool", "pool_ms"), ("rerank_all", "all_ms"),
                                     ("chunk_baseline", "baseline_ms")) if timing in ce}}})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in outcomes), encoding="utf-8")
    summary = {"split": args.split, "fingerprint": expected, "ce_batch_size": args.batch_size,
               "n_cases": len(rows), "methods": {}, "winner": locked_winner,
               "active_methods": active_methods}
    for variant in ("blind", "raw"):
        selected = [item for item in outcomes if item["variant"] == variant]
        summary["methods"][variant] = {}
        for method in active_methods:
            measures = [article_metrics(item["gold_articles"], item["rankings"][method]) for item in selected]
            summary["methods"][variant][method] = {
                "n": len(selected), "hit_count": int(sum(value["hit"] for value in measures)),
                **{metric: statistics.mean(value[metric] for value in measures) for metric in ("hit", "recall", "ndcg")},
                "latency_p50_ms": statistics.median(latency(item, method) for item in selected),
                "latency_p95_ms": float(np.percentile([latency(item, method) for item in selected], 95)),
            }
    summary["ablations"] = {}
    for variant in (("blind", "raw") if args.split == "dev" else ()):
        selected = [item for item in outcomes if item["variant"] == variant]
        summary["ablations"][variant] = {}
        for method in ("dense", "bm25", "ce"):
            summary["ablations"][variant][method] = {}
            for kind in ("structural", "summary"):
                values = [article_metrics(item["gold_articles"], item["rankings"][f"{kind}.{method}"])
                          for item in selected]
                summary["ablations"][variant][method][kind] = {
                    "n": len(values), "hit_count": int(sum(value["hit"] for value in values)),
                    **{metric: statistics.mean(value[metric] for value in values)
                       for metric in ("hit", "recall", "ndcg")}}
    blind = {item["case_id"]: item for item in outcomes if item["variant"] == "blind"}
    raw = {item["case_id"]: item for item in outcomes if item["variant"] == "raw"}
    summary["raw_minus_blind"] = {}
    summary["vs_chunk_baseline"] = {}
    for method in active_methods:
        base = [article_metrics(row["gold_articles"], blind[row["case_id"]]["rankings"][method]) for row in rows]
        other = [article_metrics(row["gold_articles"], raw[row["case_id"]]["rankings"][method]) for row in rows]
        summary["raw_minus_blind"][method] = ci(base, other, [row["case_group_id"] for row in rows])
        if method != "chunk_baseline":
            chunk_scores = [article_metrics(row["gold_articles"], blind[row["case_id"]]["rankings"]["chunk_baseline"])
                            for row in rows]
            summary["vs_chunk_baseline"][method] = ci(chunk_scores, base, [row["case_group_id"] for row in rows])
    summary["citation_groups"] = {}
    for group in ("none", "correct", "wrong"):
        group_rows = [row for row in rows if row["citation_group"] == group]
        summary["citation_groups"][group] = {}
        if not group_rows:
            continue
        for method in active_methods:
            base = [article_metrics(row["gold_articles"], blind[row["case_id"]]["rankings"][method]) for row in group_rows]
            other = [article_metrics(row["gold_articles"], raw[row["case_id"]]["rankings"][method]) for row in group_rows]
            summary["citation_groups"][group][method] = {
                "n": len(group_rows), "blind_hit": statistics.mean(value["hit"] for value in base),
                "raw_hit": statistics.mean(value["hit"] for value in other),
                "hit_delta_ci": ci(base, other, [row["case_group_id"] for row in group_rows])["hit"],
            }
    summary["pool"] = {"size_mean": statistics.mean(item["pool_size"] for item in outcomes if item["variant"] == "blind"),
                       "size_min": min(item["pool_size"] for item in outcomes if item["variant"] == "blind"),
                       "size_max": max(item["pool_size"] for item in outcomes if item["variant"] == "blind"),
                       "gold_recall_mean": statistics.mean(item["pool_gold_recall"] for item in outcomes if item["variant"] == "blind")}
    summary["truncated"] = {variant: sum(item["truncated"] for item in outcomes if item["variant"] == variant)
                            for variant in ("blind", "raw")}
    summary["ce_pairs_over_limit"] = {variant: sum(item["ce_pairs_over_limit"] for item in outcomes
                                                     if item["variant"] == variant)
                                      for variant in ("blind", "raw")}
    summary["reused_scores"] = sum(bool(item["reused_score_from"]) for item in outcomes)
    summary["mixed_refs_count"] = sum(bool(row["mixed_refs"]) for row in rows)
    if args.split == "dev":
        summary["method_deltas"] = {}
        primary = ("dense", "bm25", "rrf", "rerank_pool")
        for i, base_method in enumerate(primary):
            for candidate_method in primary[i + 1:]:
                base = [article_metrics(row["gold_articles"], blind[row["case_id"]]["rankings"][base_method])
                        for row in rows]
                candidate = [article_metrics(row["gold_articles"], blind[row["case_id"]]["rankings"][candidate_method])
                             for row in rows]
                summary["method_deltas"][f"{candidate_method} − {base_method}"] = ci(
                    base, candidate, [row["case_group_id"] for row in rows])
        summary["vs_rrf"] = {}
        for method in ("rerank_all",):
            base = [article_metrics(row["gold_articles"], blind[row["case_id"]]["rankings"]["rrf"])
                    for row in rows]
            candidate = [article_metrics(row["gold_articles"], blind[row["case_id"]]["rankings"][method])
                         for row in rows]
            summary["vs_rrf"][method] = ci(base, candidate, [row["case_group_id"] for row in rows])
        checks = []
        for row in rows:
            item = blind[row["case_id"]]
            gold = row["gold_articles"]
            checks.append({
                "pool": bool(article_metrics(gold, item["rankings"]["rerank_pool"],
                                             k=len(item["rankings"]["rerank_pool"]))["hit"]),
                "rrf": bool(article_metrics(gold, item["rankings"]["rrf"])["hit"]),
                "ce_pool": bool(article_metrics(gold, item["rankings"]["rerank_pool"])["hit"]),
                "ce_all": bool(article_metrics(gold, item["rankings"]["rerank_all"])["hit"]),
            })
        summary["error_categories"] = {
            "pool_absent": sum(not item["pool"] for item in checks),
            "pool_present_ce_miss": sum(item["pool"] and not item["ce_pool"] for item in checks),
            "pool_present_rrf_miss": sum(item["pool"] and not item["rrf"] for item in checks),
            "all84_recovers_pool_ce_miss": sum(not item["ce_pool"] and item["ce_all"] for item in checks),
            "all84_loses_pool_ce_hit": sum(item["ce_pool"] and not item["ce_all"] for item in checks),
        }
        contenders = [method for method in METHODS if method != "rerank_all" and method != "chunk_baseline"]
        summary["winner"] = max(contenders, key=lambda method: (
            summary["methods"]["blind"][method]["hit"], summary["methods"]["blind"][method]["recall"],
            summary["methods"]["blind"][method]["ndcg"],
            -summary["methods"]["blind"][method]["latency_p50_ms"], method))
    atomic_json(args.report, summary)
    report_path = ROOT / ("evals/reports/article_condition_retrieval.md" if args.split == "dev"
                          else "evals/reports/article_condition_retrieval_holdout.md")
    report_path.write_text(markdown_summary(summary), encoding="utf-8")
    print(json.dumps({"split": args.split, "n": len(rows), "winner": summary["winner"],
                      "blind": summary["methods"]["blind"]}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "ce", "quick-report", "report"])
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--summaries", type=Path, default=ANALYSIS / "article_summaries_deepseek.jsonl")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--ce-model", type=Path, default=ANALYSIS / "models/bge-reranker-v2-m3-en-ru-pytorch")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-cases", type=int, default=0, help="Resumable dev-only CE smoke limit")
    parser.add_argument("--no-baseline", action="store_false", dest="include_baseline")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    args.state = ANALYSIS / f"article_condition_v6_{args.split}_state.json"
    args.ce_cache = ANALYSIS / f"article_condition_v6_{args.split}_ce_b{args.batch_size}.json"
    args.out = ANALYSIS / f"article_condition_v6_{args.split}_outcomes.jsonl"
    args.report = ANALYSIS / f"article_condition_v6_{args.split}_report.json"
    args.dev_report = ANALYSIS / "article_condition_v6_dev_report.json"
    {"prepare": prepare, "ce": score_ce, "quick-report": quick_report, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
