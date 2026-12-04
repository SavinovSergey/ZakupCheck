#!/usr/bin/env python3
"""Combine the current article RRF with length-penalized full-text BM25 on dev."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import article_rrf, rank_cards  # noqa: E402
from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.bm25 import tokenize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article_length_penalty_dev import denominator  # noqa: E402
from scripts.eval_article_verbatim_bm25_dev import build_variants  # noqa: E402

CORPUS = ROOT / "data/law/2026-08-04-frozen/norm_units.jsonl"
QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
FROZEN = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
PENALTY = ROOT / "data/analysis/article_length_penalty_dev.json"
DETAILS = ROOT / "data/analysis/article_length_penalty_rrf_dev.json"
REPORT = ROOT / "evals/reports/article_length_penalty_rrf_dev.md"
METHODS = ("current", "replacement", "three_equal", "three_balanced", "nested")
ARTICLES = ("7", "8", "23", "33", "42")
CUTOFFS = (3, 5, 10)
PENALTY_LABEL = "b=1/log/threshold=2/strength=0.5"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows: list[dict], rankings: dict[str, dict[str, list[str]]]) -> dict:
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for k in CUTOFFS:
            values = [article_metrics(row["gold_articles"], rankings[row["case_id"]][method], k=k)
                      for row in rows]
            summary[method][str(k)] = {
                "hit": int(sum(value["hit"] for value in values)),
                "recall": statistics.mean(value["recall"] for value in values),
                "ndcg": statistics.mean(value["ndcg"] for value in values),
                "all": sum(value["recall"] == 1 for value in values),
            }
    return summary


def changes(rows: list[dict], rankings: dict[str, dict[str, list[str]]]) -> dict:
    result = {}
    for method in METHODS[1:]:
        result[method] = {}
        for k in CUTOFFS:
            gained, lost = [], []
            for row in rows:
                case_id = row["case_id"]
                gold = {f"art.{article}" for article in row["gold_articles"]}
                old = gold & set(rankings[case_id]["current"][:k])
                new = gold & set(rankings[case_id][method][:k])
                gained.extend((case_id, article) for article in sorted(new - old))
                lost.extend((case_id, article) for article in sorted(old - new))
            result[method][str(k)] = {
                "gained": gained, "lost": lost,
                "gained_by_article": dict(sorted(Counter(article for _, article in gained).items())),
                "lost_by_article": dict(sorted(Counter(article for _, article in lost).items())),
            }
    return result


def intervals(rows: list[dict], rankings: dict[str, dict[str, list[str]]]) -> dict:
    groups = [row["case_group_id"] for row in rows]
    output = {}
    for method in METHODS[1:]:
        output[method] = {}
        for k in CUTOFFS:
            old = [article_metrics(row["gold_articles"], rankings[row["case_id"]]["current"], k=k)["recall"]
                   for row in rows]
            new = [article_metrics(row["gold_articles"], rankings[row["case_id"]][method], k=k)["recall"]
                   for row in rows]
            interval = paired_group_bootstrap(old, new, groups, samples=5000, seed=20261008)
            output[method][str(k)] = {
                "mean_delta": interval.mean_delta, "low": interval.low, "high": interval.high,
            }
    return output


def main() -> None:
    units = [NormUnit.model_validate_json(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()
             if line]
    cards = build_variants(units)["full_articles"]
    documents = [tokenize(card.text) for card in cards]
    average_length = statistics.mean(len(document) for document in documents)
    divisors = [denominator(len(document), average_length, 2.0, "log", 0.5)
                for document in documents]
    index = BM25Okapi(documents, k1=1.5, b=1.0, epsilon=0.25)
    rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line]
    rows = [row for row in rows if row["split"] == "dev"]
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    penalty = json.loads(PENALTY.read_text(encoding="utf-8"))
    cases = frozen["cases"]
    if len(rows) != 139 or len(cases) != 139 or {row["case_id"] for row in rows} != set(cases):
        raise ValueError("frozen dev case IDs differ")
    if (not frozen["corpus_sha256"] == penalty["corpus_sha256"] == sha256(CORPUS) or
            not frozen["queries_sha256"] == penalty["queries_sha256"] == sha256(QUERIES)):
        raise ValueError("input fingerprints differ")
    prior_top10 = penalty["selected_top10_rankings"][PENALTY_LABEL]
    if set(prior_top10) != set(cases):
        raise ValueError("previous penalty case IDs differ")

    rankings = {}
    for row in rows:
        case_id = row["case_id"]
        case = cases[case_id]
        if case["gold_articles"] != row["gold_articles"]:
            raise ValueError(f"gold differs: {case_id}")
        dense = case["dense"]
        original_bm25 = case["bm25"]["current"]
        current = source_fusion(dense, original_bm25)
        if current != case["fused"]["current"]:
            raise ValueError(f"current RRF does not replay: {case_id}")
        raw_scores = index.get_scores(tokenize(row["blind_query"]))
        new_bm25 = rank_cards(cards, [float(score) / divisor
                                      for score, divisor in zip(raw_scores, divisors, strict=True)])
        replacement = source_fusion(dense, new_bm25)
        if replacement[:10] != prior_top10[case_id]:
            raise ValueError(f"penalized replacement does not replay: {case_id}")
        nested_bm25 = article_rrf([original_bm25, new_bm25], weights=[1, 1], k=30, limit=84)
        rankings[case_id] = {
            "current": current,
            "replacement": replacement,
            "three_equal": article_rrf([dense, original_bm25, new_bm25],
                                        weights=[1, 1, 1], k=30, limit=84),
            "three_balanced": article_rrf([dense, original_bm25, new_bm25],
                                           weights=[2, 1, 1], k=30, limit=84),
            "nested": source_fusion(dense, nested_bm25),
        }
        if any(len(ranking) != 84 or len(set(ranking)) != 84 for ranking in rankings[case_id].values()):
            raise ValueError(f"incomplete ranking: {case_id}")

    output = {
        "split": "dev", "cases": len(rows), "corpus_sha256": sha256(CORPUS),
        "queries_sha256": sha256(QUERIES), "frozen_sha256": sha256(FROZEN),
        "penalty_sha256": sha256(PENALTY), "penalty_label": PENALTY_LABEL,
        "metrics": metrics(rows, rankings), "changes": changes(rows, rankings),
        "recall_intervals": intervals(rows, rankings),
        "gold_article_top10": {
            method: {
                article: sum(f"art.{article}" in rankings[row["case_id"]][method][:10]
                             for row in rows if article in row["gold_articles"])
                for article in ARTICLES
            } for method in METHODS
        },
        "rankings": rankings,
    }
    DETAILS.parent.mkdir(parents=True, exist_ok=True)
    DETAILS.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(output), encoding="utf-8")
    print(f"wrote {DETAILS}\nwrote {REPORT}")


def report(data: dict) -> str:
    names = {
        "current": "Текущий RRF: dense + прежний BM25 (1:1)",
        "replacement": "Замена BM25: dense + полный со штрафом (1:1)",
        "three_equal": "Три сигнала: dense + прежний + полный (1:1:1)",
        "three_balanced": "Три сигнала: dense + прежний + полный (2:1:1)",
        "nested": "Сначала два BM25 (1:1), затем dense + BM25 (1:1)",
    }
    lines = [
        "# Полный BM25 со штрафом в текущем RRF · dev", "",
        "Проверены 139 `dev/blind`-кейсов. Dense и прежний BM25 из зафиксированного эксперимента сохранены; третий сигнал — BM25 по полным текстам 84 статей (`k1=1.5`, `b=1`, `epsilon=0.25`) с логарифмическим штрафом после двух средних длин: `score = BM25 / (1 + 0.5 ln(max(1, L/(2 × L̄))))`. RRF использует `k=30`. Итоговый рабочий pipeline и `holdout` не менялись.", "",
        f"Корпус SHA-256 `{data['corpus_sha256']}`; запросы `{data['queries_sha256']}`; зафиксированный trace `{data['frozen_sha256']}`; эксперимент штрафа `{data['penalty_sha256']}`. Для всех 139 кейсов текущий RRF и вариант замены воспроизведены покейсово.", "",
        "## Метрики", "",
        "`Hit` и `All` — число кейсов из 139; `Recall` и `NDCG` — средние по кейсам.", "",
        "| Метод | Hit@3 | Recall@3 | NDCG@3 | Hit@5 | Recall@5 | NDCG@5 | All@5 | Hit@10 | Recall@10 | All@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        m = data["metrics"][method]
        lines.append(f"| {names[method]} | {m['3']['hit']}/139 | {m['3']['recall']:.3f} | "
                     f"{m['3']['ndcg']:.3f} | {m['5']['hit']}/139 | {m['5']['recall']:.3f} | "
                     f"{m['5']['ndcg']:.3f} | {m['5']['all']}/139 | {m['10']['hit']}/139 | "
                     f"{m['10']['recall']:.3f} | {m['10']['all']}/139 |")
    lines += ["", "## Изменения относительно текущего RRF", "",
              "Здесь считаются отдельные gold-статьи, добавленные или потерянные на пороге. Доверительный интервал — парный bootstrap по группам связанных кейсов, 5000 повторов. Он описывает неопределённость на `dev`, а не независимую проверку после подбора метода.", "",
              "| Метод | Порог | Gold добавлено / потеряно | ΔRecall и 95% интервал |",
              "|---|---:|---:|---:|"]
    for method in METHODS[1:]:
        for k in CUTOFFS:
            change = data["changes"][method][str(k)]
            interval = data["recall_intervals"][method][str(k)]
            lines.append(f"| {names[method]} | @{k} | +{len(change['gained'])} / −{len(change['lost'])} | "
                         f"{interval['mean_delta']:+.3f} [{interval['low']:+.3f}; {interval['high']:+.3f}] |")
    lines += ["", "## Важные статьи", "",
              "Число gold-кейсов, где статья попала в итоговый top-10. Всего gold-кейсов: 7 — 12, 8 — 6, 23 — 4, 33 — 38, 42 — 91.", "",
              "| Метод | ст. 7 | ст. 8 | ст. 23 | ст. 33 | ст. 42 |",
              "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        counts = data["gold_article_top10"][method]
        lines.append(f"| {names[method]} | " + " | ".join(str(counts[article]) for article in ARTICLES) + " |")
    balanced = data["changes"]["three_balanced"]["10"]
    lines += ["", "## Вывод", "",
              "Тройной RRF с весами `2:1:1` сохраняет суммарный вес BM25 равным весу dense. Он повышает Hit@5 и Recall@5, а также Recall@10 и число кейсов со всеми gold в top-10 по сравнению с текущим RRF. Но улучшение Recall@10 мало и получено на `dev`, где варианты уже сравнивались; доверительный интервал охватывает ноль.", "",
              f"На top-10 он добавляет {len(balanced['gained'])} gold-статьи ({', '.join(f'{article}: {count}' for article, count in balanced['gained_by_article'].items())}) и теряет {len(balanced['lost'])} ({', '.join(f'{article}: {count}' for article, count in balanced['lost_by_article'].items())}). Статья 23 всё ещё уязвима. Равные веса `1:1:1` сильно поднимают top-3, но теряют три gold-попадания статьи 7 в top-10; такое улучшение нельзя оценивать только по Hit@3.", "",
              "Пока это диагностический результат: не переносить вариант в рабочий pipeline и не выбирать его по `holdout`. Полные покейсовые ранги и пары добавленных/потерянных gold находятся в `data/analysis/article_length_penalty_rrf_dev.json`.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
