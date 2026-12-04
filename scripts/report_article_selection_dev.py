#!/usr/bin/env python3
"""Rebuild the article-only dev summary from saved local rankings and timings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from schemas.corpus import NormUnit  # noqa: E402
from scripts.article_selection_common import (article_bm25, corrected_dense_cards,  # noqa: E402
                                              metric)
from scripts.run_frozen_article_rrf import build_representations  # noqa: E402
from scripts.validate_article_top5_selection_dev import bm25_restricted_selection  # noqa: E402

ANALYSIS = ROOT / "data/analysis"
SCENARIOS = ANALYSIS / "simple_scenario_dev_gold_v2.jsonl"
QUERIES = ANALYSIS / "article_condition_queries.jsonl"
FUSION = ANALYSIS / "article_verbatim_fusion_dev.json"
BM25_VIEWS = ANALYSIS / "article_bm25_query_views_dev.json"
RESERVE = ANALYSIS / "article_dense_reserve_dev.json"
LATENCY = ANALYSIS / "article_selection_latency_dev.json"
SUMMARIES = ANALYSIS / "article_summaries_deepseek.jsonl"
FROZEN_DIR = ROOT / "data/law/2026-08-04-frozen"
CORRECTED_UNITS = ROOT / "data/law/2026-08-04/norm_units.jsonl"
REPORT = ROOT / "evals/reports/article_selection_dev_final.md"
METHODS = ("dense", "bm25", "rrf", "baseline", "conservative")
LABELS = {"dense": "Dense", "bm25": "BM25, полные статьи", "rrf": "Dense + BM25 → RRF",
          "baseline": "RRF + резерв dense", "conservative": "Резерв dense + BM25 ≤3"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dev_metrics() -> tuple[dict, str, str, dict]:
    scenarios = [json.loads(line) for line in SCENARIOS.read_text(encoding="utf-8").splitlines()
                 if line]
    rows = [{"case_id": row["case_id"], "gold_articles": row["target"]["gold_articles"]}
            for row in scenarios]
    if len(rows) != 137 or len({row["case_id"] for row in rows}) != 137:
        raise ValueError("expected 137 distinct adjudicated dev cases")
    fusion, bm25_views, reserve = map(read, (FUSION, BM25_VIEWS, RESERVE))
    query_sha, gold_sha = sha(QUERIES), sha(SCENARIOS)
    if (fusion["queries_sha256"] != query_sha or bm25_views["queries_sha256"] != query_sha
            or reserve["queries_sha256"] != query_sha):
        raise ValueError("saved rankings use different queries")
    ids = {row["case_id"] for row in rows}
    if (not ids <= set(fusion["cases"]) or not ids <= set(bm25_views["rankings"])
            or not ids <= set(reserve["rankings"])):
        raise ValueError("saved rankings do not cover the adjudicated dev cases")
    query_rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines()
                  if line]
    query_rows = [row for row in query_rows if row["split"] == "dev"]
    units = [NormUnit.model_validate_json(line) for line in CORRECTED_UNITS.read_text(encoding="utf-8").splitlines()
             if line]
    corrected_bm25 = article_bm25(query_rows, units)
    if len(query_rows) != 139 or any(corrected_bm25[row["case_id"]] !=
                                     bm25_views["rankings"][row["case_id"]]["full_bm25"]
                                     for row in query_rows):
        raise ValueError("corrected-corpus BM25 differs from saved dev ranking")
    frozen_cards = build_representations(FROZEN_DIR, SUMMARIES)[2]
    corrected_cards = corrected_dense_cards(units)
    if [(card.card_id, card.text) for card in frozen_cards] != [
            (card.card_id, card.text) for card in corrected_cards]:
        raise ValueError("dense cards differ between frozen and corrected corpus")
    rankings = {name: {} for name in METHODS}
    for case_id in ids:
        dense = fusion["cases"][case_id]["dense"]
        bm25 = bm25_views["rankings"][case_id]["full_bm25"]
        rrf = bm25_views["rankings"][case_id]["full_rrf"]
        baseline = reserve["rankings"][case_id]["new_3_1_tail5"]
        conservative = bm25_restricted_selection(baseline, dense, bm25, cutoff=3, margin=0)
        if any(len(rank) != 84 or len(set(rank)) != 84
               for rank in (dense, bm25, rrf, baseline, conservative)):
            raise ValueError(f"incomplete ranking: {case_id}")
        if baseline[:3] != conservative[:3] or set(baseline[:10]) != set(conservative[:10]):
            raise ValueError(f"protected article slots changed: {case_id}")
        for name, ranking in zip(METHODS, (dense, bm25, rrf, baseline, conservative), strict=True):
            rankings[name][case_id] = ranking
    metrics = {name: metric(rows, rankings[name], 5) for name in METHODS}
    if metrics["conservative"]["hit"] != 129 or abs(metrics["conservative"]["recall"] - 0.8905109489051095) > 1e-12:
        raise ValueError("selected dev metric changed")
    return metrics, query_sha, gold_sha, metric(rows, rankings["conservative"], 10)


def main() -> None:
    metrics, query_sha, gold_sha, selected_top10 = dev_metrics()
    latency = read(LATENCY)
    if (latency["input_sha256"]["queries"] != query_sha
            or latency["input_sha256"]["gold_scenarios"] != gold_sha):
        raise ValueError("saved timing uses different dev inputs")
    ids = {json.loads(line)["case_id"] for line in SCENARIOS.read_text(encoding="utf-8").splitlines()
           if line}
    if {case["case_id"] for case in latency["case_timings"]} != ids:
        raise ValueError("saved timing does not cover the same dev cases")

    lines = ["# Поиск статей по полным запросам · итог dev", "",
             "Сравнение на одних и тех же 137 `dev`-кейсах с поздней проверенной разметкой. "
             "Исходно было 139 кейсов; два исключены после проверки решения ФАС. "
             "Запрос содержит полный довод жалобы и проверенный claim. "
             "Dense использует 226 смысловых карточек, BM25 — полные тексты 84 действующих статей; "
             "RRF объединяет рейтинги с `k=30` и равными весами. Резерв dense выбирает кандидатов "
             "после первых трёх позиций RRF. Последнее правило поднимает в top-5 статью из исходного "
             "top-10 с BM25-рангом ≤3, сохраняя первые три позиции и состав top-10.", "",
             "| Метод | Hit@5 | Recall@5 | NDCG@5 | p50 | p95 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in METHODS:
        m, t = metrics[name], latency["method_summary"][name]
        p50 = f"{t['p50_ms'] / 1000:.2f} с" if t["p50_ms"] >= 1000 else f"{t['p50_ms']:.1f} мс"
        p95 = f"{t['p95_ms'] / 1000:.2f} с" if t["p95_ms"] >= 1000 else f"{t['p95_ms']:.1f} мс"
        lines.append(f"| {LABELS[name]} | {m['hit']}/137 | {m['recall']:.4f} | "
                     f"{m['ndcg']:.4f} | {p50} | {p95} |")
    lines += ["", f"Для выбранного варианта @10: Hit {selected_top10['hit']}/137, "
              f"Recall {selected_top10['recall']:.4f}, NDCG {selected_top10['ndcg']:.4f}, "
              f"все gold-статьи найдены в {selected_top10['all']}/137 кейсах.", "",
              "`Hit@5` — хотя бы одна gold-статья в top-5. `Recall@5` — средняя "
              "доля найденных gold-статей на кейс. Задержка измерена на CPU AMD Ryzen 7 8845H "
              "после загрузки модели и построения индексов; каждый запрос кодировался заново. "
              "Время последовательных стадий суммируется. Один запрос потребовал два dense-окна. "
              "Эти замеры не включают загрузку модели или индексацию.", "",
              "Длинный вход эмбеддера определяет хвост задержки: медиана запроса 1273 токена, "
              "p95 — 5202; 10 из 137 запросов длиннее 4096 токенов. Dense-стадия заняла "
              "99,6% суммарного времени поиска. Это CPU-замер на одной машине, не оценка "
              "производительности сервиса.", "", "## Версии входов", "",
              f"- Запросы: SHA-256 `{query_sha}`.",
              f"- Проверенная dev-разметка: SHA-256 `{gold_sha}`.",
              f"- Frozen корпус: SHA-256 `{latency['input_sha256']['frozen_units']}`.",
              f"- Исправленный корпус полных статей: SHA-256 `{latency['input_sha256']['corrected_units']}`.",
              f"- Сводки статей: SHA-256 `{latency['input_sha256']['summaries']}`.", "",
              "Рейтинги и покейсовые замеры находятся в gitignored `data/analysis/`. "
              "Чтобы пересобрать этот агрегированный отчёт из локальных trace: "
              "`./.venv/bin/python scripts/report_article_selection_dev.py`. "
              "Чистый клон не содержит входных текстов и весов, поэтому не воспроизводит модельный прогон.", "",
              "Конфигурация выбрана по `dev`; затем её однократно проверили на `holdout` "
              "([отчёт](article_selection_holdout_full_query.md)). Оценка относится к поиску статей, "
              "не к точности выбора части или пункта и не к качеству юридического вывода.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
