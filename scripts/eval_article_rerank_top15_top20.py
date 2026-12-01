#!/usr/bin/env python3
"""Resumable FP32 cross-encoder comparison of current RRF top-15 and top-20."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shlex
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import ArticleCard, card_chunks, cards_fingerprint  # noqa: E402
from index.article_condition import article_metrics  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.rerank import SentenceTransformerCrossEncoder  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article23_cards import article23_variants  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.eval_article_rerank_top10 import rerank_article_cards  # noqa: E402
from scripts.run_article_condition_eval import (  # noqa: E402
    ANALYSIS, CE_MODEL, EDITION, atomic_json, eligible_rows, fingerprint, load_cards,
)

METHOD = "rrf_summary_dense_bm25"
STAGE = "verbatim_facet_dense"


def rank_pools(candidates: list[str], subsets: list[list[ArticleCard]],
               card_scores: list[dict[str, float]]) -> dict[str, list[str]]:
    """Use identical pair scores for the nested top-15 and top-20 pools."""
    if len(candidates) != 20 or len(set(candidates)) != 20 or len(subsets) != 2 or len(card_scores) != 2:
        raise ValueError("expected two representations and 20 unique articles")
    ranked = {}
    for pool in (15, 20):
        allowed = set(candidates[:pool])
        pool_cards = [[card for card in source if card.article_id in allowed] for source in subsets]
        pool_scores = [[card_scores[i][card.card_id] for card in source]
                       for i, source in enumerate(pool_cards)]
        ranked[f"rerank{pool}"] = rerank_article_cards(candidates[:pool], *pool_cards, *pool_scores)
    return ranked


def summarize(rows: list[dict], outcomes: dict[str, dict], *, pilot: bool = False,
              fingerprint_value: dict | None = None, command: str | None = None) -> str:
    lines = [
        "# Реранкинг top-15 и top-20 статей · dev/blind", "",
        "Текущий baseline: RRF `summary.dense` и BM25, `k=30`, `1:1`, "
        "с секциями ст. 42, f1 для ст. 7, исходным текстом ст. 23 и поисковой КТРУ-карточкой "
        "только в dense. Blind-запросы и кандидаты те же, что в `article23_cards_dev.json`. "
        "FP32 cross-encoder `qilowoq/bge-reranker-v2-m3-en-ru`, максимум 512 токенов, "
        "оценивает структурные карточки и смысловые/секционные карточки выбранных статей. "
        "Для ст. 23 используется исходный текст; поисковые f1/КТРУ-подсказки в CE не подаются. "
        "Оценки нескольких карточек сворачиваются максимумом до статьи, далее два CE-рейтинга "
        "объединяются article-level RRF `k=30`, `1:1`. Оценки top-20 вычислены один раз, "
        "top-15 получен ограничением того же score-trace; gold в модель не передавался. "
        "Holdout не использовался.", "",
        f"Кейсов: {len(rows)}." + (" Детерминированный пилот; не итоговая оценка 139 dev-кейсов."
                                if pilot else ""), "",
        "| Порог | Метод | Hit | Recall | NDCG | All-hit |",
        "|---|---|---:|---:|---:|---:|",
    ]
    groups = [row["case_group_id"] for row in rows]
    for k in (3, 5, 10):
        for method in ("baseline", "rerank15", "rerank20"):
            values = [article_metrics(row["gold_articles"], outcomes[row["case_id"]][method], k=k) for row in rows]
            lines.append(f"| @{k} | `{method}` | {int(sum(x['hit'] for x in values))}/{len(rows)} "
                         f"| {statistics.mean(x['recall'] for x in values):.3f} "
                         f"| {statistics.mean(x['ndcg'] for x in values):.3f} "
                         f"| {sum(x['recall'] == 1 for x in values)}/{len(rows)} |")
    if not pilot:
        hit10 = {
            method: int(sum(article_metrics(row["gold_articles"], outcomes[row["case_id"]][method], k=10)["hit"]
                            for row in rows))
            for method in ("baseline", "rerank15", "rerank20")
        }
        lines.extend(["", "## Вывод на полной dev-выборке", "",
                      f"Исходный RRF: {hit10['baseline']}/{len(rows)} Hit@10; "
                      f"CE top-15: {hit10['rerank15']}/{len(rows)}; "
                      f"CE top-20: {hit10['rerank20']}/{len(rows)}. "
                      "Оба варианта чистой CE-перестановки уступают исходному рейтингу; "
                      "расширение пула с 15 до 20 статей ещё сильнее снижает качество. "
                      "Не заменять ими текущий первый этап. Потолок пула ниже показывает, "
                      "что запас кандидатов есть, но данный CE не умеет надёжно сохранять "
                      "уже найденные gold-статьи.", ""])
    lines.extend(["", "## Потолок при идеальной перестановке кандидатов", "",
                  "Gold применяется только здесь, после скоринга CE, для оценки потенциала пула.", "",
                  "| Пул | Hit@10 | Recall@10 | NDCG@10 |",
                  "|---|---:|---:|---:|"])
    for pool in (15, 20):
        oracle = []
        for row in rows:
            candidates = outcomes[row["case_id"]]["candidates"][:pool]
            gold = {f"art.{article}" if not article.startswith("art.") else article
                    for article in row["gold_articles"]}
            ranking = [article for article in candidates if article in gold] + [
                article for article in candidates if article not in gold]
            oracle.append(article_metrics(row["gold_articles"], ranking, k=10))
        lines.append(f"| {pool} | {int(sum(x['hit'] for x in oracle))}/{len(rows)} | "
                     f"{statistics.mean(x['recall'] for x in oracle):.3f} | "
                     f"{statistics.mean(x['ndcg'] for x in oracle):.3f} |")
    lines.extend(["", "## Парные изменения относительно baseline", "",
                  "95% group-bootstrap по `case_group_id`, 5000 повторов, seed 20261008.", "",
                  "| Вариант | Порог | ΔHit [95% CI] | ΔRecall [95% CI] | ΔNDCG [95% CI] |",
                  "|---|---|---:|---:|---:|"])
    for method in ("rerank15", "rerank20"):
        for k in (3, 5, 10):
            before = [article_metrics(row["gold_articles"], outcomes[row["case_id"]]["baseline"], k=k) for row in rows]
            after = [article_metrics(row["gold_articles"], outcomes[row["case_id"]][method], k=k) for row in rows]
            cells = []
            for metric in ("hit", "recall", "ndcg"):
                ci = paired_group_bootstrap([x[metric] for x in before], [x[metric] for x in after],
                                            groups, samples=5000, seed=20261008)
                delta = statistics.mean(x[metric] - y[metric] for x, y in zip(after, before, strict=True))
                cells.append(f"{delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}]")
            lines.append(f"| `{method}` | @{k} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Дополнительные пять кандидатов: top-20 − top-15", "",
                  "| Порог | ΔHit [95% CI] | ΔRecall [95% CI] | ΔNDCG [95% CI] |",
                  "|---|---:|---:|---:|"])
    for k in (3, 5, 10):
        before = [article_metrics(row["gold_articles"], outcomes[row["case_id"]]["rerank15"], k=k) for row in rows]
        after = [article_metrics(row["gold_articles"], outcomes[row["case_id"]]["rerank20"], k=k) for row in rows]
        cells = []
        for metric in ("hit", "recall", "ndcg"):
            ci = paired_group_bootstrap([x[metric] for x in before], [x[metric] for x in after],
                                        groups, samples=5000, seed=20261008)
            delta = statistics.mean(x[metric] - y[metric] for x, y in zip(after, before, strict=True))
            cells.append(f"{delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}]")
        lines.append(f"| @{k} | " + " | ".join(cells) + " |")
    timings = [item["latency_ms"] / 1000 for item in outcomes.values() if not item.get("reused_from")]
    pairs = [item["pairs"] for item in outcomes.values() if not item.get("reused_from")]
    if timings:
        lines.extend(["", f"CE latency p50/p95: {statistics.median(timings):.1f}/"
                      f"{sorted(timings)[int(.95 * (len(timings) - 1))]:.1f} с на уникальный запрос; "
                      f"в среднем {statistics.mean(pairs):.1f} пар запрос–карточка. "
                      "Это только CE, без первого этапа. У top-15 задержка при отдельном запуске "
                      "ожидается меньше, но здесь оценивается по общему top-20 score-trace.", ""])
    lines.extend(["## Переходы Hit@10", ""])
    for method, reference in (("rerank15", "baseline"), ("rerank20", "baseline"),
                              ("rerank20", "rerank15")):
        gains, losses = [], []
        for row in rows:
            case = outcomes[row["case_id"]]
            old = article_metrics(row["gold_articles"], case[reference], k=10)["hit"]
            new = article_metrics(row["gold_articles"], case[method], k=10)["hit"]
            if new and not old:
                gains.append(row["case_id"])
            if old and not new:
                losses.append(row["case_id"])
        lines.append(f"- `{method}` против `{reference}`: приобретены {len(gains)} кейса ({', '.join(gains) or 'нет'}), "
                     f"потеряны {len(losses)} ({', '.join(losses) or 'нет'}).")
    lines.extend(["", "## Какие gold-статьи вытеснены из top-10", ""])
    for method in ("rerank15", "rerank20"):
        lost = Counter()
        for row in rows:
            case = outcomes[row["case_id"]]
            gold = {article if article.startswith("art.") else f"art.{article}"
                    for article in row["gold_articles"]}
            lost.update(gold & set(case["baseline"][:10]) - set(case[method][:10]))
        lines.append(f"- `{method}`: " + (", ".join(f"{article} — {count}"
                     for article, count in lost.most_common()) or "не было"))
    if fingerprint_value:
        lines.extend(["", f"Корпус SHA-256: `{fingerprint_value['base']['corpus_sha256']}`; "
                      f"структурные карточки: `{fingerprint_value['structural_sha256']}`; "
                      f"смысловые карточки: `{fingerprint_value['summary_sha256']}`; "
                      f"первый этап: `{fingerprint_value['first_stage_sha256']}`; "
                      f"batch_size={fingerprint_value['batch_size']}."])
    command = command or ".venv/bin/python scripts/eval_article_rerank_top15_top20.py"
    lines.extend(["", "Покейсовые запросы и CE scores находятся только в gitignored "
                  "`data/analysis/`. "
                  f"Воспроизведение: `{command}`; "
                  "`--report-only` обновляет отчёт без модели.", ""])
    if pilot:
        lines.extend(["На пилоте 95% интервалы лишь ориентировочны; по ним нельзя фиксировать "
                      "конфигурацию или открывать holdout. Подвыборка выбрана SHA-256 от "
                      "`case_group_id:case_id` без просмотра gold.", ""])
    return "\n".join(lines)


def reachable_misses(rows: list[dict], first_stage: dict, outcomes: dict[str, dict],
                     *, pilot: bool = False) -> str:
    """Diagnose all baseline Hit@10 misses whose gold is in the top-20 pool."""
    explanation = ("Эти кейсы отобраны **по gold после оценки пула**, поэтому не входят дополнительно "
                   "в метрики случайной тридцатки. Это диагностический разбор, не оценка качества."
                   if pilot else
                   "Все три кейса уже входят в метрики 139 dev-кейсов. Они выделены здесь "
                   "только для диагностики исходных промахов, достижимых внутри пула top-20.")
    lines = ["## Три достижимых исходных промаха · целевой разбор", "",
             explanation, "",
             "| Кейс | Gold | Исходный лучший ранг | Ранг CE/15 | Ранг CE/20 |",
             "|---|---|---:|---:|---:|"]
    count = 0
    for row in rows:
        ranking = first_stage[f"{row['case_id']}:blind"][STAGE][METHOD]
        gold = {article if article.startswith("art.") else f"art.{article}"
                for article in row["gold_articles"]}
        if gold & set(ranking[:10]) or not gold & set(ranking[:20]):
            continue
        count += 1
        if row["case_id"] not in outcomes:
            raise ValueError(f"missing targeted CE score for {row['case_id']}")
        case = outcomes[row["case_id"]]
        best = lambda values: min((i for i, article in enumerate(values, 1) if article in gold), default=None)
        values = [best(ranking), best(case["rerank15"]), best(case["rerank20"])]
        lines.append(f"| `{row['case_id']}` | {', '.join(sorted(gold))} | "
                     + " | ".join(str(value) if value is not None else "—" for value in values) + " |")
    lines.extend(["", f"Всего достижимых промахов среди 139 dev-кейсов: {count}. "
                  "Прочие исходные промахи не могут быть исправлены перестановкой этих 20 кандидатов.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=None,
                        help="deterministic gold-blind dev pilot")
    parser.add_argument("--case-id", action="append", default=None,
                        help="score a specific dev case for diagnostic use; repeatable")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--state", type=Path, default=ANALYSIS / "article_condition_v6_dev_state.json")
    parser.add_argument("--trace", type=Path, default=ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--targeted-trace", type=Path,
                        default=ANALYSIS / "article_rerank_top15_top20_targeted.json")
    parser.add_argument("--summaries", type=Path, default=ANALYSIS / "article_summaries_deepseek.jsonl")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--ce-model", type=Path, default=ANALYSIS / "models/bge-reranker-v2-m3-en-ru-pytorch")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article_rerank_top15_top20_dev.json")
    parser.add_argument("--seed-trace", type=Path, action="append", default=[],
                        help="reuse FP32 scores from a trace with an identical fingerprint")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article_rerank_top15_top20_dev.md")
    args = parser.parse_args()
    rows = eligible_rows(args.queries, "dev")
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.state.read_text(encoding="utf-8"))
    if state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("stale dev query/card state")
    prior = json.loads(args.trace.read_text(encoding="utf-8"))
    if prior["fingerprint"]["base"] != state["fingerprint"]:
        raise ValueError("stale first-stage article trace")
    units = [NormUnit.model_validate_json(line) for line in (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    summary = replacement_cards(cards["summary"], units)
    article23 = next(unit for unit in units if unit.level == "article" and unit.article == "23" and not unit.is_repealed)
    summary = article23_variants(summary, article23)[0]["verbatim"]
    fp = {
        "base": state["fingerprint"], "first_stage_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "structural_sha256": cards_fingerprint(cards["structural"]),
        "summary_sha256": cards_fingerprint(summary),
        "model": CE_MODEL, "precision": "fp32", "max_length": 512, "batch_size": args.batch_size,
        "split": "dev", "query_variant": "blind", "pool": 20,
    }
    cache = {"fingerprint": fp, "rows": {}}
    if args.out.exists():
        cache = json.loads(args.out.read_text(encoding="utf-8"))
        if cache["fingerprint"] != fp:
            raise ValueError("rerank cache fingerprint changed")
    valid_ids = {row["case_id"] for row in rows}
    for seed_path in args.seed_trace:
        seed = json.loads(seed_path.read_text(encoding="utf-8"))
        if seed["fingerprint"] != fp:
            raise ValueError(f"seed trace fingerprint changed: {seed_path}")
        for case_id, result in seed["rows"].items():
            if case_id not in valid_ids:
                raise ValueError(f"seed contains non-dev case: {case_id}")
            existing = cache["rows"].get(case_id)
            if existing is not None and existing != result:
                raise ValueError(f"conflicting CE scores for {case_id}")
            cache["rows"][case_id] = result
    if args.seed_trace:
        atomic_json(args.out, cache)
    scorer = None
    if not args.report_only and len(cache["rows"]) < len(rows):
        scorer = SentenceTransformerCrossEncoder(str(args.ce_model), max_length=512, batch_size=args.batch_size)
        if any(str(p.dtype) != "torch.float32" for p in scorer.model.model.parameters()):
            raise ValueError("cross-encoder is not FP32")
    if args.case_id is not None:
        wanted = set(args.case_id)
        work_rows = [row for row in rows if row["case_id"] in wanted]
        if len(work_rows) != len(wanted):
            raise ValueError("unknown or duplicate case id")
    elif args.sample_size is not None:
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
        baseline = prior["rankings"][key][STAGE][METHOD]
        if len(baseline) < 20 or len(set(baseline[:20])) != 20:
            raise ValueError(f"invalid top-20 candidate ranking: {case_id}")
        candidates = baseline[:20]
        duplicate = next((name for name, item in cache["rows"].items()
                          if item["query"] == query and item["candidates"] == candidates), None)
        if duplicate:
            cache["rows"][case_id] = {**cache["rows"][duplicate], "reused_from": duplicate}
        else:
            selected = set(candidates)
            subsets = [[card for card in source if card.article_id in selected]
                       for source in (cards["structural"], summary)]
            start = time.perf_counter()
            scores = [scorer.score(query, card_chunks(source, row["edition_id"])) for source in subsets]
            elapsed = (time.perf_counter() - start) * 1000
            card_scores = [{card.card_id: score for card, score in zip(source, values, strict=True)}
                           for source, values in zip(subsets, scores, strict=True)]
            ranked = rank_pools(candidates, subsets, card_scores)
            cache["rows"][case_id] = {
                "query": query, "candidates": candidates, "baseline": baseline[:10], **ranked,
                "latency_ms": elapsed, "pairs": sum(map(len, subsets)), "card_scores": card_scores,
            }
        atomic_json(args.out, cache)
        completed = sum(row["case_id"] in cache["rows"] for row in work_rows)
        print(f"scored {completed}/{len(work_rows)}: {case_id}", flush=True)
    if args.case_id is None and all(row["case_id"] in cache["rows"] for row in work_rows) and (args.sample_size is not None or len(cache["rows"]) == len(rows)):
        command = ".venv/bin/python scripts/eval_article_rerank_top15_top20.py"
        for flag, value in (("--sample-size", args.sample_size), ("--batch-size", args.batch_size),
                            ("--out", args.out), ("--report", args.report)):
            if value is not None:
                command += f" {flag} {shlex.quote(str(value))}"
        report_text = summarize(work_rows if args.sample_size is not None else rows,
                                {row["case_id"]: cache["rows"][row["case_id"]] for row in work_rows}
                                if args.sample_size is not None else cache["rows"],
                                pilot=args.sample_size is not None, fingerprint_value=fp,
                                command=command)
        all_scored = dict(cache["rows"])
        if args.targeted_trace.exists():
            targeted = json.loads(args.targeted_trace.read_text(encoding="utf-8"))
            if targeted["fingerprint"] != fp:
                raise ValueError("targeted trace fingerprint changed")
            all_scored.update(targeted["rows"])
        reachable = [row for row in rows if not (
            {article if article.startswith("art.") else f"art.{article}" for article in row["gold_articles"]}
            & set(prior["rankings"][f"{row['case_id']}:blind"][STAGE][METHOD][:10]))
            and ({article if article.startswith("art.") else f"art.{article}" for article in row["gold_articles"]}
                 & set(prior["rankings"][f"{row['case_id']}:blind"][STAGE][METHOD][:20]))]
        if all(row["case_id"] in all_scored for row in reachable):
            report_text += "\n" + reachable_misses(rows, prior["rankings"], all_scored,
                                                       pilot=args.sample_size is not None)
        args.report.write_text(report_text, encoding="utf-8")
        print(f"complete: {args.report}", flush=True)
    elif args.report_only:
        raise ValueError(f"only {len(cache['rows'])}/{len(rows)} cases have CE scores")


if __name__ == "__main__":
    main()
