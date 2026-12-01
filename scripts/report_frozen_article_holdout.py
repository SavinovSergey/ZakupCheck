#!/usr/bin/env python3
"""Aggregate a one-shot holdout trace without publishing case-level data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.error_analysis import paired_group_bootstrap  # noqa: E402
from scripts.replay_article_rrf import DEFAULT_SNAPSHOT, METHODS, metrics, summarize  # noqa: E402
from scripts.run_frozen_article_rrf import EXPECTED_CARDS, EXPECTED_CORPUS  # noqa: E402

DEFAULT_TRACE = ROOT / "data/analysis/frozen_article_rrf_holdout.json"
DEFAULT_REPORT = ROOT / "evals/reports/article_rrf_holdout.md"
METHOD_LABELS = {"summary.dense": "Dense", "bm25": "BM25", "rrf_summary_dense_bm25": "RRF (зафиксированный)"}


def _ci(values: list[float], groups: list[str]) -> tuple[float, float]:
    interval = paired_group_bootstrap([0.0] * len(values), values, groups,
                                      samples=5000, seed=20261008)
    return interval.low, interval.high


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def build_report(trace: dict, dev_snapshot: dict) -> str:
    if trace.get("split") != "holdout" or trace.get("partial") is not False:
        raise ValueError("expected a complete holdout trace")
    if trace.get("corpus_sha256") != EXPECTED_CORPUS or trace.get("cards_sha256") != EXPECTED_CARDS:
        raise ValueError("frozen corpus/cards do not match")
    cases = trace.get("cases")
    if not isinstance(cases, list) or len(cases) != 50:
        raise ValueError("expected 50 holdout cases")
    if len({case["case_id"] for case in cases}) != 50:
        raise ValueError("duplicate case IDs")
    groups = [case["case_group_id"] for case in cases]
    if len(set(groups)) != 49:
        raise ValueError("expected 49 holdout groups")
    if dev_snapshot.get("stage") != "verbatim_facet_dense":
        raise ValueError("dev snapshot is not the frozen variant")
    dev = summarize(dev_snapshot)
    lines = [
        "# Однократная проверка article-RRF на holdout", "",
        "Проверена конфигурация `verbatim_facet_dense`, выбранная на 139 dev-парах: "
        "dense `Roflmax/bge-m3-russian-legal` по смысловым карточкам, BM25 по "
        "структурным и смысловым карточкам, затем article-level RRF `k=30`, "
        "веса `1:1`. Статья 42 разбита на секции, у статьи 7 добавлена карточка "
        "`f1`, статья 23 представлена исходным текстом и КТРУ-карточкой только "
        "для dense. Cross-encoder не применялся. Параметры после просмотра "
        "holdout не менялись.", "",
        f"Проверено **50 пар, 49 групп закупок**. Корпус: `2026-08-04`, "
        f"SHA-256 `{EXPECTED_CORPUS}`; карточки SHA-256 `{EXPECTED_CARDS}`. "
        "Gold-метки использованы только для подсчёта метрик после ранжирования. "
        "Подробные результаты, доводы и условия остаются в gitignored `data/analysis/`.", "",
    ]
    for variant in ("blind", "raw"):
        lines += [f"## {variant}", "", "| Метод | Порог | Hit | Recall | NDCG | All-hit |",
                  "|---|---:|---:|---:|---:|---:|"]
        for method in METHODS:
            for cutoff in (3, 5, 10):
                values = [metrics(case["gold_articles"], case["rankings"][variant][method], cutoff)
                          for case in cases]
                hit = int(sum(value[0] for value in values))
                recall = statistics.mean(value[1] for value in values)
                ndcg = statistics.mean(value[2] for value in values)
                all_hit = int(sum(value[3] for value in values))
                lines.append(f"| {METHOD_LABELS[method]} | @{cutoff} | {hit}/50 | "
                             f"{_fmt(recall)} | {_fmt(ndcg)} | {all_hit}/50 |")
        lines.append("")
    method = "rrf_summary_dense_bm25"
    lines += ["## Сопоставление с dev", "", "| Метрика RRF @10 | Dev/blind (139) | Holdout/blind (50) | 95% CI holdout по группам |",
              "|---|---:|---:|---:|"]
    for label, index, dev_key in (("Hit", 0, "hit_count"), ("Recall", 1, "recall"),
                                  ("NDCG", 2, "ndcg")):
        values = [metrics(case["gold_articles"], case["rankings"]["blind"][method], 10)[index]
                  for case in cases]
        dev_value = dev["variants"]["blind"][method]["10"][dev_key]
        dev_text = f"{dev_value}/139" if label == "Hit" else _fmt(dev_value)
        holdout_text = f"{int(sum(values))}/50" if label == "Hit" else _fmt(statistics.mean(values))
        low, high = _ci(values, groups)
        lines.append(f"| {label} | {dev_text} | {holdout_text} | [{_fmt(low)}; {_fmt(high)}] |")
    lines += ["", "Интервалы — percentile bootstrap по `case_group_id`, 5000 повторов, "
              "seed `20261008`. Dev и holdout — разные выборки, поэтому разница между "
              "их строками не является парной оценкой эффекта.", ""]
    blind = [metrics(case["gold_articles"], case["rankings"]["blind"][method], 10)
             for case in cases]
    raw = [metrics(case["gold_articles"], case["rankings"]["raw"][method], 10)
           for case in cases]
    lines += ["## RRF против отдельных источников на holdout/blind", "",
              "Разность зафиксированного RRF и каждого источника при @10; "
              "95% интервалы — парный bootstrap по группам:", "",
              "| Сравнение | ΔHit [95% CI] | ΔRecall [95% CI] | ΔNDCG [95% CI] |",
              "|---|---:|---:|---:|"]
    for base_method in METHODS[:2]:
        baseline = [metrics(case["gold_articles"], case["rankings"]["blind"][base_method], 10)
                    for case in cases]
        deltas = []
        for index in (0, 1, 2):
            interval = paired_group_bootstrap([value[index] for value in baseline],
                                              [value[index] for value in blind], groups,
                                              samples=5000, seed=20261008)
            deltas.append(f"{interval.mean_delta:+.3f} "
                          f"[{interval.low:+.3f}; {interval.high:+.3f}]")
        lines.append(f"| RRF − {METHOD_LABELS[base_method]} | " + " | ".join(deltas) + " |")
    lines.append("")
    lines += ["## Влияние явных ссылок в доводе", "",
              "Разница `raw − blind` для того же RRF @10 (парный bootstrap по группам):", "",
              "| Метрика | Разница | 95% CI |", "|---|---:|---:|"]
    for label, index in (("Hit", 0), ("Recall", 1), ("NDCG", 2)):
        interval = paired_group_bootstrap([value[index] for value in blind],
                                          [value[index] for value in raw], groups,
                                          samples=5000, seed=20261008)
        lines.append(f"| {label} | {interval.mean_delta:+.3f} | "
                     f"[{interval.low:+.3f}; {interval.high:+.3f}] |")
    lines += ["", "## Задержка и ограничения", ""]
    for variant in ("blind", "raw"):
        latency = sorted(case["latency_ms"][variant] for case in cases)
        p50 = statistics.median(latency)
        p95 = latency[int(0.95 * (len(latency) - 1))]
        lines.append(f"- {variant}: p50 {p50:.0f} мс, p95 {p95:.0f} мс на запрос "
                     "(после однократного кодирования карточек).")
    lines += ["", f"Кодирование карточек при запуске заняло {trace['card_build_s']:.1f} с. "
              "Набор содержит только положительные пары: метрики не показывают "
              "способность обнаруживать отсутствие нарушения или юридическую "
              "корректность замечания. Семь holdout-пар происходят из прежнего "
              "eval-набора; это отложенная, но не полностью внешняя проверка. "
              "Дальнейшие изменения retriever нельзя выбирать по этому holdout.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--dev-snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    if args.out.resolve() != DEFAULT_REPORT.resolve():
        parser.error("aggregate report must be written to the frozen report path")
    report = build_report(json.loads(args.trace.read_text(encoding="utf-8")),
                          json.loads(args.dev_snapshot.read_text(encoding="utf-8")))
    args.out.write_text(report, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
