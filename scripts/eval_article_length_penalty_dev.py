#!/usr/bin/env python3
"""Dev-only length penalties for BM25 over complete source article texts."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import rank_cards  # noqa: E402
from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.bm25 import tokenize  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article_verbatim_bm25_dev import build_variants  # noqa: E402

CORPUS = ROOT / "data/law/2026-08-04-frozen/norm_units.jsonl"
QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
FROZEN = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
DETAILS = ROOT / "data/analysis/article_length_penalty_dev.json"
REPORT = ROOT / "evals/reports/article_length_penalty_dev.md"
GOLD_ARTICLES = ("7", "8", "23", "33", "42")
CUTOFFS = (3, 5, 10)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def denominator(length: int, average: float, threshold: float, kind: str, strength: float) -> float:
    ratio = max(1.0, length / (threshold * average))
    if kind == "none":
        return 1.0
    if kind == "power":
        return ratio ** strength
    if kind == "log":
        return 1.0 + strength * math.log(ratio)
    raise ValueError(f"unknown penalty: {kind}")


def metrics_for(rows: list[dict], rankings: dict[str, list[str]]) -> dict:
    result = {}
    for k in CUTOFFS:
        values = [article_metrics(row["gold_articles"], rankings[row["case_id"]], k=k)
                  for row in rows]
        result[str(k)] = {
            "hit": int(sum(v["hit"] for v in values)),
            "recall": statistics.mean(v["recall"] for v in values),
            "ndcg": statistics.mean(v["ndcg"] for v in values),
            "all": sum(v["recall"] == 1 for v in values),
        }
    return result


def main() -> None:
    units = [NormUnit.model_validate_json(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()
             if line]
    cards = build_variants(units)["full_articles"]
    documents = [tokenize(card.text) for card in cards]
    lengths = [len(document) for document in documents]
    average_length = statistics.mean(lengths)
    rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line]
    rows = [row for row in rows if row["split"] == "dev"]
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    cases = frozen["cases"]
    if len(rows) != 139 or len(cases) != 139 or {row["case_id"] for row in rows} != set(cases):
        raise ValueError("frozen dev case IDs differ")
    if frozen["corpus_sha256"] != sha256(CORPUS) or frozen["queries_sha256"] != sha256(QUERIES):
        raise ValueError("frozen corpus or query fingerprint differs")
    for row in rows:
        case = cases[row["case_id"]]
        if case["gold_articles"] != row["gold_articles"] or len(case["dense"]) != 84:
            raise ValueError(f"frozen case differs: {row['case_id']}")

    all_results = []
    selected_rankings = {}
    for b in (0.75, 1.0):
        index = BM25Okapi(documents, k1=1.5, b=b, epsilon=0.25)
        raw_scores = {row["case_id"]: index.get_scores(tokenize(row["blind_query"]))
                      for row in rows}
        if any(min(scores) < 0 for scores in raw_scores.values()):
            raise ValueError("ratio penalty requires nonnegative BM25 scores")
        configs = [("none", 1.0, 0.0)]
        for threshold in (1.0, 2.0):
            for kind in ("power", "log"):
                configs.extend((kind, threshold, strength)
                               for strength in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0))
        for kind, threshold, strength in configs:
            label = f"b={b:g}/{kind}/threshold={threshold:g}/strength={strength:g}"
            divisors = [denominator(length, average_length, threshold, kind, strength)
                        for length in lengths]
            bm25_rankings = {}
            fused_rankings = {}
            exposures = Counter()
            for row in rows:
                case_id = row["case_id"]
                scores = [float(score) / divisor
                          for score, divisor in zip(raw_scores[case_id], divisors, strict=True)]
                bm25_rank = rank_cards(cards, scores)
                fused_rank = source_fusion(cases[case_id]["dense"], bm25_rank)
                bm25_rankings[case_id] = bm25_rank
                fused_rankings[case_id] = fused_rank
                exposures.update(bm25_rank[:5])
            if b == 0.75 and kind == "none":
                for row in rows:
                    case_id = row["case_id"]
                    if (bm25_rankings[case_id] != cases[case_id]["bm25"]["full_articles"] or
                            fused_rankings[case_id] != cases[case_id]["fused"]["full_articles"]):
                        raise ValueError(f"full-text baseline mismatch: {case_id}")
            record = {
                "label": label, "b": b, "kind": kind, "threshold": threshold,
                "strength": strength, "metrics": metrics_for(rows, fused_rankings),
                "article_93_bm25_top5": exposures["art.93"],
                "gold_article_top10": {
                    article: sum(f"art.{article}" in fused_rankings[row["case_id"]][:10]
                                 for row in rows if article in row["gold_articles"])
                    for article in GOLD_ARTICLES
                },
                "gold_article_bm25_median_rank": {
                    article: statistics.median(
                        bm25_rankings[row["case_id"]].index(f"art.{article}") + 1
                        for row in rows if article in row["gold_articles"])
                    for article in GOLD_ARTICLES
                },
            }
            all_results.append(record)
            if (kind == "none" or
                    (b, kind, threshold, strength) in {
                        (0.75, "power", 1.0, 0.2),
                        (0.75, "power", 1.0, 0.3),
                        (0.75, "log", 1.0, 0.3),
                        (1.0, "power", 1.0, 0.3),
                        (1.0, "log", 1.0, 0.5),
                        (1.0, "power", 2.0, 0.5),
                        (1.0, "log", 2.0, 0.5),
                        (0.75, "power", 1.0, 1.0),
                        (0.75, "log", 1.0, 2.0),
                    }):
                selected_rankings[label] = {case_id: ranking[:10]
                                            for case_id, ranking in fused_rankings.items()}

    current = {row["case_id"]: cases[row["case_id"]]["fused"]["current"] for row in rows}
    output = {
        "split": "dev", "cases": len(rows), "cards": len(cards),
        "corpus_sha256": sha256(CORPUS), "queries_sha256": sha256(QUERIES),
        "frozen_sha256": sha256(FROZEN), "average_bm25_tokens": average_length,
        "current_metrics": metrics_for(rows, current),
        "current_gold_article_top10": {
            article: sum(f"art.{article}" in current[row["case_id"]][:10]
                         for row in rows if article in row["gold_articles"])
            for article in GOLD_ARTICLES
        },
        "configurations": all_results, "selected_top10_rankings": selected_rankings,
    }
    DETAILS.parent.mkdir(parents=True, exist_ok=True)
    DETAILS.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(output), encoding="utf-8")
    print(f"wrote {DETAILS}\nwrote {REPORT}")


def report(data: dict) -> str:
    configs = {record["label"]: record for record in data["configurations"]}
    selected = [
        "b=0.75/none/threshold=1/strength=0",
        "b=1/none/threshold=1/strength=0",
        "b=0.75/power/threshold=1/strength=0.2",
        "b=0.75/power/threshold=1/strength=0.3",
        "b=0.75/log/threshold=1/strength=0.3",
        "b=1/power/threshold=1/strength=0.3",
        "b=1/log/threshold=1/strength=0.5",
        "b=1/power/threshold=2/strength=0.5",
        "b=1/log/threshold=2/strength=0.5",
        "b=0.75/power/threshold=1/strength=1",
        "b=0.75/log/threshold=1/strength=2",
    ]
    lines = [
        "# Штраф за длину для BM25 по полным статьям · dev", "",
        "139 `dev/blind`-кейсов, 84 полных исходных текста статей. Меняется только BM25-рейтинг: dense и итоговый RRF (`k=30`, веса 1:1) взяты из зафиксированного эксперимента. `holdout` и рабочий pipeline не затрагивались.", "",
        f"Корпус SHA-256 `{data['corpus_sha256']}`; запросы `{data['queries_sha256']}`; зафиксированный trace `{data['frozen_sha256']}`. Средняя длина документа: {data['average_bm25_tokens']:.1f} BM25-токена. При `b=0.75` без дополнительного штрафа все 139 BM25- и RRF-ранжирований покейсово совпали с предыдущим экспериментом.", "",
        "## Формулы", "",
        "Пусть `r = max(1, L/(t × L̄))`, где `L` — длина статьи в BM25-токенах, `L̄` — средняя длина, `t` — порог. Степенной вариант: `score = BM25 / r^α`. Логарифмический вариант: `score = BM25 / (1 + λ ln r)`. При `t=2` дополнительный штраф начинается лишь после удвоенной средней длины. Параметры BM25: `k1=1.5`, `epsilon=0.25`; меняется `b=0.75` или `1.0`.", "",
        "Полная сетка: обе функции × два порога (`t=1,2`) × семь сил (`0.05, 0.1, 0.2, 0.3, 0.5, 1, 2`) × два значения `b`, плюс два варианта без штрафа. Все результаты и выбранные покейсовые top-10 находятся в `data/analysis/article_length_penalty_dev.json`.", "",
        "## Результаты", "",
        "`Hit`, `All` — число кейсов из 139; `Recall` и `NDCG` — средние по кейсам. Колонка 93 показывает число попаданий статьи 93 в BM25 top-5 из 139 запросов.", "",
        "| Метод | Hit@3 | Recall@3 | Hit@5 | Recall@5 | NDCG@5 | All@5 | Hit@10 | Recall@10 | All@10 | 93 в BM25 @5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    current = data["current_metrics"]
    lines.append("| Текущий RRF | " + " | ".join([
        f"{current['3']['hit']}/139", f"{current['3']['recall']:.3f}",
        f"{current['5']['hit']}/139", f"{current['5']['recall']:.3f}",
        f"{current['5']['ndcg']:.3f}", f"{current['5']['all']}/139",
        f"{current['10']['hit']}/139", f"{current['10']['recall']:.3f}",
        f"{current['10']['all']}/139", "—",
    ]) + " |")
    for label in selected:
        item = configs[label]
        name = f"b={item['b']:g}, " + (
            "без штрафа" if item["kind"] == "none" else
            f"{item['kind']} t={item['threshold']:g}, сила={item['strength']:g}")
        m = item["metrics"]
        lines.append("| " + name + " | " + " | ".join([
            f"{m['3']['hit']}/139", f"{m['3']['recall']:.3f}",
            f"{m['5']['hit']}/139", f"{m['5']['recall']:.3f}",
            f"{m['5']['ndcg']:.3f}", f"{m['5']['all']}/139",
            f"{m['10']['hit']}/139", f"{m['10']['recall']:.3f}",
            f"{m['10']['all']}/139", str(item["article_93_bm25_top5"]),
        ]) + " |")
    lines += ["", "## Проверка важных статей", "",
              "Число gold-кейсов, где статья попала в итоговый top-10. Всего gold-кейсов: статья 7 — 12, 8 — 6, 23 — 4, 33 — 38, 42 — 91.", "",
              "| Метод | ст. 7 | ст. 8 | ст. 23 | ст. 33 | ст. 42 |",
              "|---|---:|---:|---:|---:|---:|"]
    lines.append("| Текущий RRF | " + " | ".join(
        str(data["current_gold_article_top10"][article]) for article in GOLD_ARTICLES) + " |")
    for label in selected:
        item = configs[label]
        name = f"b={item['b']:g}, " + (
            "без штрафа" if item["kind"] == "none" else
            f"{item['kind']} t={item['threshold']:g}, сила={item['strength']:g}")
        counts = item["gold_article_top10"]
        lines.append("| " + name + " | " + " | ".join(str(counts[article]) for article in GOLD_ARTICLES) + " |")
    reference = configs["b=0.75/none/threshold=1/strength=0"]
    candidate = configs["b=1/log/threshold=2/strength=0.5"]
    lines += ["", "## Вывод", "",
              f"Для статьи 7 медианный BM25-ранг на её gold-кейсах почти не меняется: {reference['gold_article_bm25_median_rank']['7']:g} → {candidate['gold_article_bm25_median_rank']['7']:g} при `b=1`, логарифмическом штрафе `t=2`, `λ=0.5`. У статьи 23 ранг улучшается с {reference['gold_article_bm25_median_rank']['23']:g} до {candidate['gold_article_bm25_median_rank']['23']:g}, но этого всё ещё недостаточно для попадания в итоговый top-10.", "",
              "Умеренный штраф уменьшает частоту сверхдлинной статьи 93 и иногда улучшает полный BM25, но не закрывает основную слепую зону статей 7, 8 и 23. Порог `t=2` сохраняет результат длинных gold-статей 33 и 42, однако короткие статьи по-прежнему не возвращаются. Более сильный штраф постепенно поднимает отдельные короткие статьи ценой вытеснения gold-статьи 42 и падения качества top-5.", "",
              "Это подбор на том же `dev`, поэтому лучший параметр сетки нельзя считать подтверждённым улучшением. По отношению к текущему RRF с прежним BM25-индексом полный текст со штрафом по-прежнему хуже по Recall@10. Следующий шаг — исследовать причину слабого лексического ранга коротких статей без отказа от полного текста: например, отдельный сигнал покрытия редких терминов запроса или объединение полного и короткого представлений статьи.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
