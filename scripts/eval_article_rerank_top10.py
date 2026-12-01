#!/usr/bin/env python3
"""Resumable dev/blind FP32 cross-encoder rerank of the current article top-10."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import ArticleCard, card_chunks, cards_fingerprint, rank_cards  # noqa: E402
from index.article_condition import article_metrics, representation_fusion  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.rerank import SentenceTransformerCrossEncoder  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.run_article_condition_eval import (  # noqa: E402
    ANALYSIS, CE_MODEL, EDITION, atomic_json, eligible_rows, fingerprint, load_cards,
)

METHOD = "rrf_summary_dense_bm25"


def rerank_article_cards(
    candidates: list[str], structural: list[ArticleCard], summary: list[ArticleCard],
    structural_scores: list[float], summary_scores: list[float],
) -> list[str]:
    """Collapse multi-card scores to articles before fusing two CE rankings."""
    if len(candidates) != len(set(candidates)) or len(structural) != len(structural_scores) or len(summary) != len(summary_scores):
        raise ValueError("invalid candidate list or score counts")
    if {card.article_id for card in structural} != set(candidates) or {card.article_id for card in summary} != set(candidates):
        raise ValueError("both representations must cover every candidate")
    ranking = representation_fusion(rank_cards(structural, structural_scores), rank_cards(summary, summary_scores))
    if len(ranking) != len(candidates):
        raise ValueError("reranking changed candidate set")
    return ranking


def markdown_report(rows: list[dict], outcomes: dict[str, dict], *, fingerprint_value: dict, pilot: bool,
                    trace_path: Path) -> str:
    groups = [row["case_group_id"] for row in rows]
    lines = [
        "# Cross-encoder поверх top-10 статей: dev/blind", "",
        f"FP32 `{fingerprint_value['ce_model']}`, `max_length={fingerprint_value['max_length']}`. Вход: те же blind-запросы (довод + оспариваемое условие); кандидаты — первые 10 разных статей текущего RRF после подкарточек ст. 42. Cross-encoder оценивает структурную карточку и все смысловые/секционные карточки каждой статьи; тематические оценки сворачиваются максимумом до статьи, два рейтинга объединяются article-level RRF (`k=30`, `1:1`). Gold не используется для выбора карточек или ранжирования. Состав десяти статей не меняется, поэтому Hit@10 останется тем же по построению.", "",
        f"Корпус SHA-256 `{fingerprint_value['corpus_sha256']}`; карточки `{fingerprint_value['cards_sha256']}`. {len(rows)} dev-кейсов; holdout не открывался.", "",
        "| Порог | Hit baseline → CE | Recall baseline → CE | NDCG baseline → CE | 95% CI ΔHit |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in (3, 5, 10):
        old = [article_metrics(row["gold_articles"], outcomes[row["case_id"]]["baseline"], k=k) for row in rows]
        new = [article_metrics(row["gold_articles"], outcomes[row["case_id"]]["reranked"], k=k) for row in rows]
        ci = paired_group_bootstrap([item["hit"] for item in old], [item["hit"] for item in new], groups,
                                    samples=5000, seed=20261008)
        avg = lambda values, metric: statistics.mean(item[metric] for item in values)
        lines.append(
            f"| @{k} | {int(sum(item['hit'] for item in old))}/{len(rows)} → {int(sum(item['hit'] for item in new))}/{len(rows)} "
            f"| {avg(old, 'recall'):.3f} → {avg(new, 'recall'):.3f} | {avg(old, 'ndcg'):.3f} → {avg(new, 'ndcg'):.3f} "
            f"| [{ci.low:+.3f}, {ci.high:+.3f}] |"
        )
    timings = [item["latency_ms"] for item in outcomes.values() if not item.get("reused_from")]
    pair_count = sum(item["token_audit"]["pairs"] for item in outcomes.values())
    truncated = sum(item["token_audit"]["over_512"] for item in outcomes.values())
    over_limit = sum(item["token_audit"].get("over_limit", item["token_audit"]["over_512"]) for item in outcomes.values())
    structural_pairs = sum(item["token_audit"]["structural_pairs"] for item in outcomes.values())
    structural_truncated = sum(item["token_audit"]["structural_over_512"] for item in outcomes.values())
    query_lengths = [item["token_audit"]["query_tokens"] for item in outcomes.values()]
    lines.extend([
        "", f"Уникальных пар запрос+кандидаты: {len(timings)}; CE latency p50/p95: "
        f"{statistics.median(timings) / 1000:.1f}/{sorted(timings)[int(0.95 * (len(timings) - 1))] / 1000:.1f} с. "
        "Это только время cross-encoder, без первого этапа поиска.", "",
        f"Токен-аудит до усечения: {truncated}/{pair_count} пар длиннее 512 токенов, "
        f"в том числе {structural_truncated}/{structural_pairs} структурных пар; "
        f"медиана длины запроса — {statistics.median(query_lengths):.0f} токенов. "
        f"При фактическом лимите {fingerprint_value['max_length']} усекались бы {over_limit}/{pair_count} пар. "
        "Пары длиннее лимита обрезаются при скоринге; это возможная причина потери сигнала, а не доказанная единственная причина.", "",
        "## Перестановки и статья 42", "",
    ])
    for k in (3, 5):
        baseline_hit = [article_metrics(row["gold_articles"], outcomes[row["case_id"]]["baseline"], k=k)["hit"] for row in rows]
        reranked_hit = [article_metrics(row["gold_articles"], outcomes[row["case_id"]]["reranked"], k=k)["hit"] for row in rows]
        win = sum(int(not old and bool(new)) for old, new in zip(baseline_hit, reranked_hit, strict=True))
        loss = sum(int(bool(old) and not new) for old, new in zip(baseline_hit, reranked_hit, strict=True))
        lines.append(f"Hit@{k}: {win} кейсов вошли, {loss} вышли.")
    for gold in (True, False):
        subset = [row for row in rows if ("42" in row["gold_articles"]) == gold]
        counts = [sum("art.42" in outcomes[row["case_id"]][stage][:3] for row in subset)
                  for stage in ("baseline", "reranked")]
        lines.append(f"Статья 42 в top-3, {'при gold' if gold else 'без gold'}: "
                     f"{counts[0]} → {counts[1]} из {len(subset)} кейсов.")
    lines.extend([
        "Попадание статьи вне gold не доказывает её юридическую нерелевантность.", "",
        f"Покейсовые запросы, карточки и рейтинги — только в gitignored `{trace_path.resolve().relative_to(ROOT)}`. "
        "Для воспроизведения указать те же `--ce-model`, `--ce-model-id`, `--max-length`, `--out`, `--report` и `--sample-size`; "
        "пересчёт отчёта без весов модели: добавить `--report-only`.", "",
    ])
    if pilot:
        lines.extend(["Это **пилот на детерминированной подвыборке**, а не итоговая оценка 139 dev-кейсов. "
                      "Кейсы выбраны по SHA-256 от `case_group_id:case_id` без просмотра gold; "
                      "интервалы на такой малой подвыборке только ориентировочны. Не выбирать конфигурацию и не открывать holdout по этому пилоту.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None, help="dev smoke-run; no report until full or sampled run")
    parser.add_argument("--sample-size", type=int, default=None, help="deterministic gold-blind dev pilot")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--state", type=Path, default=ANALYSIS / "article_condition_v6_dev_state.json")
    parser.add_argument("--article42-trace", type=Path, default=ANALYSIS / "article42_sections_dev.json")
    parser.add_argument("--summaries", type=Path, default=ANALYSIS / "article_summaries_deepseek.jsonl")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--ce-model", type=Path, default=ANALYSIS / "models/bge-reranker-v2-m3-en-ru-pytorch")
    parser.add_argument("--ce-model-id", default=CE_MODEL)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article_rerank_top10_blind_b48.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article_rerank_top10_blind.md")
    args = parser.parse_args()
    if args.max_length < 32:
        raise ValueError("max-length must be at least 32")
    rows = eligible_rows(args.queries, "dev")
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.state.read_text(encoding="utf-8"))
    if state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("stale or wrong dev state")
    old = json.loads(args.article42_trace.read_text(encoding="utf-8"))
    if old["fingerprint"]["base"] != state["fingerprint"]:
        raise ValueError("stale article42 experiment")
    units = [NormUnit.model_validate_json(line) for line in (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    summary_cards = replacement_cards(cards["summary"], units)
    if cards_fingerprint(summary_cards) != old["fingerprint"]["modified_cards"]:
        raise ValueError("article42 cards changed")
    fingerprint_value = {
        "corpus_sha256": state["fingerprint"]["corpus_sha256"],
        "cards_sha256": cards_fingerprint(cards["structural"] + summary_cards),
        "ce_model": args.ce_model_id, "max_length": args.max_length, "precision": "fp32", "batch_size": args.batch_size,
        "split": "dev", "variant": "blind", "candidate_count": 10,
    }
    cache = {"fingerprint": fingerprint_value, "rows": {}}
    if args.out.exists():
        cache = json.loads(args.out.read_text(encoding="utf-8"))
        if cache["fingerprint"] != fingerprint_value:
            raise ValueError("rerank cache fingerprint changed")
    scorer = None
    if not args.report_only:
        scorer = SentenceTransformerCrossEncoder(str(args.ce_model), max_length=args.max_length, batch_size=args.batch_size)
        if any(str(parameter.dtype) != "torch.float32" for parameter in scorer.model.model.parameters()):
            raise ValueError("cross-encoder is not FP32")
    if args.sample_size is not None:
        if not 1 <= args.sample_size <= len(rows):
            raise ValueError("sample size outside dev range")
        work_rows = sorted(rows, key=lambda row: hashlib.sha256(
            f"20261008:{row['case_group_id']}:{row['case_id']}".encode()).hexdigest())[:args.sample_size]
    else:
        work_rows = rows if args.max_cases is None else rows[:args.max_cases]
    for row in work_rows:
        case_id = row["case_id"]
        if case_id in cache["rows"]:
            continue
        key = f"{case_id}:blind"
        query = state["rows"][key]["query"]
        candidates = old["rows"][key]["new"][METHOD][:10]
        if len(candidates) != 10 or len(set(candidates)) != 10:
            raise ValueError(f"invalid baseline top-10: {case_id}")
        duplicate = next((prior for prior, value in cache["rows"].items()
                          if value["query"] == query and value["baseline"] == candidates), None)
        if duplicate:
            cache["rows"][case_id] = {**cache["rows"][duplicate], "reused_from": duplicate}
        else:
            chosen = set(candidates)
            subsets = [[card for card in items if card.article_id in chosen]
                       for items in (cards["structural"], summary_cards)]
            start = time.perf_counter()
            scores = [scorer.score(query, card_chunks(items, row["edition_id"])) for items in subsets]
            latency_ms = (time.perf_counter() - start) * 1000
            reranked = rerank_article_cards(candidates, *subsets, *scores)
            cache["rows"][case_id] = {
                "query": query, "baseline": candidates, "reranked": reranked,
                "latency_ms": latency_ms, "pairs": sum(len(items) for items in subsets),
                "card_scores": [{card.card_id: score for card, score in zip(items, values, strict=True)}
                                for items, values in zip(subsets, scores, strict=True)],
            }
        atomic_json(args.out, cache)
        print(f"scored {len(cache['rows'])}/{len(rows)}: {case_id}", flush=True)
    report_rows = work_rows if args.sample_size is not None else rows
    if all(row["case_id"] in cache["rows"] for row in report_rows) and (args.sample_size is not None or len(cache["rows"]) == len(rows)):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.ce_model), local_files_only=True)
        by_card_id = {card.card_id: card for card in cards["structural"] + summary_cards}
        for row in report_rows:
            item = cache["rows"][row["case_id"]]
            if "token_audit" in item:
                continue
            ids = [card_id for scores in item["card_scores"] for card_id in scores]
            lengths = [len(tokens) for tokens in tokenizer(
                [item["query"]] * len(ids), [by_card_id[card_id].text for card_id in ids],
                truncation=False, add_special_tokens=True, padding=False,
            )["input_ids"]]
            structural_lengths = [n for card_id, n in zip(ids, lengths, strict=True) if card_id.endswith(":structural")]
            item["token_audit"] = {
                "pairs": len(lengths), "over_512": sum(n > 512 for n in lengths),
                "over_limit": sum(n > args.max_length for n in lengths),
                "structural_pairs": len(structural_lengths),
                "structural_over_512": sum(n > 512 for n in structural_lengths),
                "query_tokens": len(tokenizer(item["query"], add_special_tokens=False)["input_ids"]),
            }
        atomic_json(args.out, cache)
        report_outcomes = {row["case_id"]: cache["rows"][row["case_id"]] for row in report_rows}
        args.report.write_text(markdown_report(report_rows, report_outcomes, fingerprint_value=fingerprint_value,
                                               pilot=args.sample_size is not None, trace_path=args.out), encoding="utf-8")
        print(f"complete: {args.report}", flush=True)
    elif args.report_only:
        raise ValueError(f"only {len(cache['rows'])}/{len(rows)} cases have CE scores")


if __name__ == "__main__":
    main()
