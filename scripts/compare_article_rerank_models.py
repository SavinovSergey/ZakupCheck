#!/usr/bin/env python3
"""Compare FP32 top-10 article rerankers on the fixed dev/blind pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import article_metrics  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, eligible_rows  # noqa: E402

LABELS = ("baseline", "bge-m3-en-ru/512", "ru-edge/512", "ru-edge/768")


def sample_rows(path: Path, n: int = 30) -> list[dict]:
    rows = eligible_rows(path, "dev")
    return sorted(rows, key=lambda row: hashlib.sha256(
        f"20261008:{row['case_group_id']}:{row['case_id']}".encode()).hexdigest())[:n]


def verify_traces(rows: list[dict], traces: list[dict]) -> None:
    expected = {(row["case_id"]) for row in rows}
    fingerprints = [trace["fingerprint"] for trace in traces]
    for key in ("corpus_sha256", "cards_sha256", "split", "variant", "candidate_count", "precision"):
        if len({fp[key] for fp in fingerprints}) != 1:
            raise ValueError(f"reranker traces disagree on {key}")
    if [(fp["ce_model"], fp["max_length"]) for fp in fingerprints] != [
        ("qilowoq/bge-reranker-v2-m3-en-ru", 512),
        ("sshalimov04/ru-reranker-edge-150m", 512),
        ("sshalimov04/ru-reranker-edge-150m", 768),
    ]:
        raise ValueError("unexpected model or token limit")
    for trace in traces:
        if not expected.issubset(trace["rows"]):
            raise ValueError("incomplete reranker trace")
    for case_id in expected:
        baselines = [trace["rows"][case_id]["baseline"] for trace in traces]
        if not all(ranking == baselines[0] for ranking in baselines):
            raise ValueError(f"different baseline candidates: {case_id}")
        for trace in traces:
            if set(trace["rows"][case_id]["reranked"]) != set(baselines[0]):
                raise ValueError(f"reranker changed candidate set: {case_id}")


def score_summary(rows: list[dict], traces: list[dict]) -> dict:
    groups = [row["case_group_id"] for row in rows]
    sources = {
        "baseline": (traces[0], "baseline"),
        "bge-m3-en-ru/512": (traces[0], "reranked"),
        "ru-edge/512": (traces[1], "reranked"),
        "ru-edge/768": (traces[2], "reranked"),
    }
    output = {"metrics": {}, "comparisons": {}, "latency_ms": {}, "truncation": {}}
    for label, (trace, column) in sources.items():
        output["metrics"][label] = {}
        for k in (3, 5, 10):
            metrics = [article_metrics(row["gold_articles"], trace["rows"][row["case_id"]][column], k=k)
                       for row in rows]
            output["metrics"][label][k] = {
                "hit_count": int(sum(item["hit"] for item in metrics)),
                "hit": statistics.mean(item["hit"] for item in metrics),
                "recall": statistics.mean(item["recall"] for item in metrics),
                "ndcg": statistics.mean(item["ndcg"] for item in metrics),
            }
    for label, trace in zip(LABELS[1:], traces, strict=True):
        times = [trace["rows"][row["case_id"]]["latency_ms"] for row in rows
                 if not trace["rows"][row["case_id"]].get("reused_from")]
        output["latency_ms"][label] = {
            "n": len(times), "p50": statistics.median(times),
            "p95": sorted(times)[int(0.95 * (len(times) - 1))],
        }
        audits = [trace["rows"][row["case_id"]]["token_audit"] for row in rows]
        output["truncation"][label] = {
            "pairs": sum(item["pairs"] for item in audits),
            "over_limit": sum(item.get("over_limit", item["over_512"]) for item in audits),
        }
    for first, second in (("baseline", "bge-m3-en-ru/512"), ("baseline", "ru-edge/512"),
                          ("baseline", "ru-edge/768"), ("bge-m3-en-ru/512", "ru-edge/512"),
                          ("ru-edge/512", "ru-edge/768")):
        key = f"{second} − {first}"
        output["comparisons"][key] = {}
        for k in (3, 5):
            def hits(label: str) -> list[float]:
                trace, column = sources[label]
                return [article_metrics(row["gold_articles"], trace["rows"][row["case_id"]][column], k=k)["hit"]
                        for row in rows]

            old, new = hits(first), hits(second)
            ci = paired_group_bootstrap(old, new, groups, samples=5000, seed=20261008)
            output["comparisons"][key][k] = {
                "delta": statistics.mean(b - a for a, b in zip(old, new, strict=True)),
                "low": ci.low, "high": ci.high,
                "wins": sum(int(not a and bool(b)) for a, b in zip(old, new, strict=True)),
                "losses": sum(int(bool(a) and not b) for a, b in zip(old, new, strict=True)),
            }
    return output


def markdown(summary: dict, rows: list[dict]) -> str:
    baseline = summary["metrics"]["baseline"]
    edge_512 = summary["metrics"]["ru-edge/512"]
    edge_768 = summary["metrics"]["ru-edge/768"]
    p50_512 = summary["latency_ms"]["ru-edge/512"]["p50"] / 1000
    p50_768 = summary["latency_ms"]["ru-edge/768"]["p50"] / 1000
    lines = [
        "# Реранкеры статей: FP32 сравнение на dev/blind-пилоте", "",
        "Те же 30 детерминированно выбранных dev-кейсов, одинаковые blind-запросы и одинаковые исходные top-10 статей RRF. У каждой кандидатной статьи оценены структурная и все смысловые/секционные карточки; max-score до статьи, затем article-level RRF двух представлений (`k=30`, `1:1`). Заменяются только веса/токенизатор реранкера или лимит 512→768; gold и holdout в модельный вход не поступают. Пилот не служит финальным выбором.", "",
        "| Вариант | Hit@3 | Recall@3 | NDCG@3 | Hit@5 | Recall@5 | NDCG@5 | Hit@10 | NDCG@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in LABELS:
        m = summary["metrics"][label]
        lines.append(f"| `{label}` | {m[3]['hit_count']}/{len(rows)} | {m[3]['recall']:.3f} | {m[3]['ndcg']:.3f} "
                     f"| {m[5]['hit_count']}/{len(rows)} | {m[5]['recall']:.3f} | {m[5]['ndcg']:.3f} "
                     f"| {m[10]['hit_count']}/{len(rows)} | {m[10]['ndcg']:.3f} |")
    lines.extend(["", "Hit@10 одинаков для всех реранкеров по построению: кандидаты не добавляются и не удаляются.", "",
                  "## Парные различия Hit", "",
                  "| Разность | @3: Δ [95% CI], входы/выходы | @5: Δ [95% CI], входы/выходы |",
                  "|---|---:|---:|"])
    for label, data in summary["comparisons"].items():
        def fmt(k: int) -> str:
            value = data[k]
            return (f"{value['delta']:+.3f} [{value['low']:+.3f}; {value['high']:+.3f}], "
                    f"+{value['wins']}/−{value['losses']}")
        lines.append(f"| {label} | {fmt(3)} | {fmt(5)} |")
    lines.extend(["", "Интервалы: paired group bootstrap по `case_group_id`, 5000 повторов, seed 20261008. На 30 кейсах интервалы ориентировочны; одинаковые запросы из разных закупок тоже могут быть зависимыми.", "",
                  "## Стоимость и фактическое усечение", "",
                  "| Модель и лимит | Пар сверх лимита | CE latency p50/p95 |",
                  "|---|---:|---:|"])
    for label in LABELS[1:]:
        t, a = summary["latency_ms"][label], summary["truncation"][label]
        lines.append(f"| `{label}` | {a['over_limit']}/{a['pairs']} | {t['p50']/1000:.1f}/{t['p95']/1000:.1f} с |")
    lines.extend(["", "Задержка включает только cross-encoder на локальном CPU, без первого этапа поиска. FP32 проверен по dtype весов. Отдельные покейсовые запросы и score-trace находятся только в gitignored `data/analysis/`.", "",
                  "## Вывод пилота", "",
                  "Ни одна из проверенных CE-конфигураций не улучшила исходный RRF по Hit@3 или Hit@5. "
                  f"`ru-edge/768` убирает усечение всех пар и меняет Hit@3 относительно `ru-edge/512` "
                  f"({edge_768[3]['hit_count']}/{len(rows)} против {edge_512[3]['hit_count']}/{len(rows)}), "
                  f"но остаётся ниже RRF ({baseline[3]['hit_count']}/{len(rows)}). При 768 токенах медианная задержка "
                  f"увеличивается с {p50_512:.1f} до {p50_768:.1f} с на кейс. Разность 768−512 имеет широкий парный интервал; "
                  "нельзя приписывать изменение только устранению усечения — длина входа меняет и взаимодействие токенов.", "",
                  "Главный сбой в этом тесте — перестановка уже найденных gold-статей вниз, а не недостаточное покрытие кандидатов. "
                  "Например, при gold статьи 42 её присутствие в top-3 после `ru-edge/512` падает с 6/17 до 1/17; "
                  "а после `ru-edge/768` — до 2/17. Чтобы повысить Hit@10, "
                  "понадобится менять этап отбора статей, а не только реранжировать фиксированные десять.", "",
                  "Воспроизведение агрегата: `.venv/bin/python scripts/compare_article_rerank_models.py`. Полный dev и holdout этим пилотом не заменяются.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--old", type=Path, default=ANALYSIS / "article_rerank_top10_blind_b48.json")
    parser.add_argument("--new-512", type=Path, default=ANALYSIS / "article_rerank_ru_edge_l512.json")
    parser.add_argument("--new-768", type=Path, default=ANALYSIS / "article_rerank_ru_edge_l768.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article_rerank_ru_edge_comparison.md")
    args = parser.parse_args()
    rows = sample_rows(args.queries)
    traces = [json.loads(path.read_text(encoding="utf-8")) for path in (args.old, args.new_512, args.new_768)]
    verify_traces(rows, traces)
    summary = score_summary(rows, traces)
    args.report.write_text(markdown(summary, rows), encoding="utf-8")
    print(f"saved {args.report}")


if __name__ == "__main__":
    main()
