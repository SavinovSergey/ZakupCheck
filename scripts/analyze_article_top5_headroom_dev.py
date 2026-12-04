#!/usr/bin/env python3
"""Diagnose gold-article misses at top-5 and oracle ceilings for a fixed top-10."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import article_metrics  # noqa: E402

QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
RANKINGS = ROOT / "data/analysis/article_dense_reserve_dev.json"
FROZEN = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
BM25_VIEWS = ROOT / "data/analysis/article_bm25_query_views_dev.json"
DETAILS = ROOT / "data/analysis/article_top5_headroom_dev.json"
REPORT = ROOT / "evals/reports/article_top5_headroom_dev.md"
METHOD = "new_3_1_tail5"


def fingerprint(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def metrics(gold: list[str], ranking: list[str]) -> dict[str, float]:
    result = article_metrics(gold, ranking, k=5)
    result["all"] = float(result["recall"] == 1)
    return result


def aggregate(values: list[dict[str, float]]) -> dict[str, float | int]:
    return {
        "hit": int(sum(value["hit"] for value in values)),
        "recall": statistics.mean(value["recall"] for value in values),
        "ndcg": statistics.mean(value["ndcg"] for value in values),
        "all": int(sum(value["all"] for value in values)),
    }


def weighted_fixed_top3(
    ranking: list[str], dense: list[str], bm25: list[str], *, dense_weight: float, k: int
) -> list[str]:
    """Keep the article pool and top three; reserve dense #1, then fill by rank score."""
    pool = ranking[:10]
    dense_ranks = {article: i + 1 for i, article in enumerate(dense)}
    bm25_ranks = {article: i + 1 for i, article in enumerate(bm25)}
    head = pool[:3]
    if dense[0] not in head:
        head.append(dense[0])
    candidates = [article for article in pool if article not in head]
    score = lambda article: (
        dense_weight / (k + dense_ranks[article]) + 1 / (k + bm25_ranks[article])
    )
    candidates.sort(key=lambda article: (-score(article), ranking.index(article)))
    head += candidates[:5 - len(head)]
    return head + [article for article in pool if article not in head] + ranking[10:]


def load_and_analyze() -> dict:
    rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line]
    rows = [row for row in rows if row["split"] == "dev"]
    saved = json.loads(RANKINGS.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    bm25_views = json.loads(BM25_VIEWS.read_text(encoding="utf-8"))
    ids = {row["case_id"] for row in rows}
    if len(rows) != len(ids) or len(rows) != 139 or ids != set(saved["rankings"]):
        raise ValueError("The 139 dev IDs do not match the saved rankings")
    if ids != set(frozen["cases"]) or ids != set(bm25_views["rankings"]):
        raise ValueError("Input ranking IDs do not match")
    if (fingerprint(QUERIES) != saved["queries_sha256"] or
            fingerprint(FROZEN) != saved["frozen_sha256"] or
            fingerprint(BM25_VIEWS) != saved["bm25_views_sha256"]):
        raise ValueError("Input ranking fingerprints do not match")

    case_details = []
    scores = defaultdict(list)
    article_counts: dict[str, Counter] = defaultdict(Counter)
    candidate_gains = []
    candidate_losses = []
    for row in sorted(rows, key=lambda item: item["case_id"]):
        case_id = row["case_id"]
        gold = [f"art.{article}" for article in row["gold_articles"]]
        ranking = saved["rankings"][case_id][METHOD]
        if len(ranking) != len(set(ranking)) or len(ranking) != 84:
            raise ValueError(f"Invalid article ranking: {case_id}")
        if row["gold_articles"] != frozen["cases"][case_id]["gold_articles"]:
            raise ValueError(f"Gold articles differ: {case_id}")
        top10 = ranking[:10]
        oracle_free = [article for article in top10 if article in gold]
        oracle_free += [article for article in top10 if article not in gold]
        oracle_fixed3 = ranking[:3]
        oracle_fixed3 += [article for article in ranking[3:10] if article in gold]
        oracle_fixed3 += [article for article in ranking[3:10] if article not in gold]
        scores["actual"].append(metrics(gold, ranking))
        scores["oracle_fixed_top10"].append(metrics(gold, oracle_free))
        scores["oracle_fixed_top3"].append(metrics(gold, oracle_fixed3))
        dense = frozen["cases"][case_id]["dense"]
        bm25 = bm25_views["rankings"][case_id]["full_bm25"]
        weighted = weighted_fixed_top3(ranking, dense, bm25, dense_weight=0.5, k=30)
        if weighted[:3] != ranking[:3] or set(weighted[:10]) != set(ranking[:10]):
            raise ValueError(f"Candidate changed frozen pool or top three: {case_id}")
        scores["weighted_fixed_top3"].append(metrics(gold, weighted))
        candidate_gains.extend((case_id, article) for article in gold if article in weighted[:5] and article not in ranking[:5])
        candidate_losses.extend((case_id, article) for article in gold if article not in weighted[:5] and article in ranking[:5])

        gold_details = []
        for article in gold:
            final_rank = ranking.index(article) + 1
            bucket = "top3" if final_rank <= 3 else "ranks4_5" if final_rank <= 5 else "ranks6_10" if final_rank <= 10 else "beyond10"
            article_counts[article][bucket] += 1
            gold_details.append({
                "article": article,
                "final_rank": final_rank,
                "bucket": bucket,
                "dense_rank": frozen["cases"][case_id]["dense"].index(article) + 1,
                "bm25_rank": bm25_views["rankings"][case_id]["full_bm25"].index(article) + 1,
                "rrf_rank": bm25_views["rankings"][case_id]["full_rrf"].index(article) + 1,
            })
        case_details.append({
            "case_id": case_id,
            "case_group_id": row["case_group_id"],
            "citation_group": row["citation_group"],
            "source_cohort": row["source_cohort"],
            "top10": top10,
            "gold": gold_details,
        })

    aggregate_scores = {key: aggregate(value) for key, value in scores.items()}
    for key in ("hit", "recall", "ndcg", "all"):
        actual = aggregate_scores["actual"][key]
        expected = saved["metrics"][METHOD]["5"][key]
        if abs(actual - expected) > 1e-12:
            raise ValueError(f"Saved metric mismatch: {key}: {actual} vs {expected}")
    for key in ("hit", "recall", "all"):
        actual = aggregate_scores["oracle_fixed_top10"][key]
        expected = saved["metrics"][METHOD]["10"][key]
        if abs(actual - expected) > 1e-12:
            raise ValueError(f"Top-10 ceiling mismatch: {key}: {actual} vs {expected}")

    return {
        "split": "dev",
        "method": METHOD,
        "cases": len(rows),
        "gold_pairs": sum(len(case["gold"]) for case in case_details),
        "input_sha256": {
            "queries": fingerprint(QUERIES),
            "rankings": fingerprint(RANKINGS),
            "frozen_dense": fingerprint(FROZEN),
            "bm25_views": fingerprint(BM25_VIEWS),
        },
        "metrics_at_5": aggregate_scores,
        "weighted_fixed_top3": {
            "formula": "0.5/(30+dense_rank) + 1/(30+bm25_rank)",
            "gains": candidate_gains,
            "losses": candidate_losses,
        },
        "article_counts": {article: dict(counts) for article, counts in sorted(article_counts.items())},
        "cases_with_any_gold_below_5": sum(any(g["final_rank"] > 5 for g in c["gold"]) for c in case_details),
        "cases_with_no_gold_at_5": sum(all(g["final_rank"] > 5 for g in c["gold"]) for c in case_details),
        "cases_with_no_gold_at_10": sum(all(g["final_rank"] > 10 for g in c["gold"]) for c in case_details),
        "case_details": case_details,
    }


def write_report(data: dict) -> None:
    actual = data["metrics_at_5"]["actual"]
    oracle = data["metrics_at_5"]["oracle_fixed_top10"]
    fixed3 = data["metrics_at_5"]["oracle_fixed_top3"]
    weighted = data["metrics_at_5"]["weighted_fixed_top3"]
    counts = data["article_counts"]
    rows = [
        "# Пропуски gold-статей в top-5 и потолок при фиксированном top-10 · dev", "",
        "Основа: 139 `dev`-кейсов, 181 пара «кейс — gold-статья». Использован вариант "
        "`new_3_1_tail5` из `article_dense_reserve_dev.json`: RRF top-3 → dense top-1 → "
        "RRF до top-5 → оставшиеся dense top-5 → RRF. `holdout` и рабочий pipeline не использовались.", "",
        "## Потолок top-5", "",
        "Рейтинг **top-10 как множество статей фиксирован**. Oracle свободно переставляет эти "
        "10 статей, зная gold; это верхняя граница, а не достижимая без подсказки оценка. "
        "Во второй границе позиции 1–3 исходной выдачи остаются на месте, переставляются только 4–10. "
        "`Hit` и `All` — число кейсов из 139; `Recall` и `NDCG` усреднены по кейсам.", "",
        "| Режим | Hit@5 | Recall@5 | NDCG@5 | All@5 |", "|---|---:|---:|---:|---:|",
        f"| Текущий эксперимент | {actual['hit']}/139 | {actual['recall']:.4f} | {actual['ndcg']:.4f} | {actual['all']}/139 |",
        f"| Oracle, неизменный top-10 | {oracle['hit']}/139 | {oracle['recall']:.4f} | {oracle['ndcg']:.4f} | {oracle['all']}/139 |",
        f"| Oracle, также закреплён top-3 | {fixed3['hit']}/139 | {fixed3['recall']:.4f} | {fixed3['ndcg']:.4f} | {fixed3['all']}/139 |", "",
        f"Для попадания в top-5 доступен выигрыш +{oracle['hit']-actual['hit']} кейсов по Hit, "
        f"+{oracle['recall']-actual['recall']:.4f} по Recall, "
        f"+{oracle['all']-actual['all']} кейсов по All. Эти три потолка равны текущим метрикам@10, "
        "поскольку в каждом кейсе не более трёх gold-статей и все найденные в top-10 "
        "помещаются в top-5. NDCG@5 может вырасти сильнее: свободный oracle "
        "переносит уже найденные gold-статьи на первые позиции. При закреплённом "
        f"top-3 граница NDCG@5 — {fixed3['ndcg']:.4f} (+{fixed3['ndcg']-actual['ndcg']:.4f}).", "",
        "## Какие статьи не попали", "",
        "Числа ниже относятся к отдельным gold-указаниям; один кейс может содержать несколько статей.", "",
        "| Gold-статья | Всего | 1–3 | 4–5 | 6–10 | >10 | Пропуски @5 |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for article in sorted(counts, key=lambda a: int(a.removeprefix("art.").split(".")[0])):
        c = counts[article]
        a, b, d, e = (c.get(key, 0) for key in ("top3", "ranks4_5", "ranks6_10", "beyond10"))
        rows.append(f"| {article} | {a+b+d+e} | {a} | {b} | {d} | {e} | {d+e} |")
    rows += ["", 
        "Всего: 150/181 gold-указаний в top-5; **13 на местах 6–10** и "
        "**18 за пределами top-10**. В 30 кейсах хотя бы одна gold-статья ниже top-5; "
        "в 10 кейсах нет ни одной в top-5, из них 8 исправимы перестановкой top-10.", "",
        "**Основной резерв внутри top-10:** ст. 7 — 4 случая, ст. 42 — 4, "
        "ст. 31 — 3, ст. 14 и 33 — по 1. Статьи 8 (6/6), 23 (4/4) "
        "и ещё 5 случаев ст. 7 лежат ниже top-10; одним rerank top-10 их не вернуть.", "",
        "## Случаи, исправимые перестановкой top-10", "",
        "Ранг BM25 — поиск по полным текстам статей с настроенным штрафом длины; "
        "RRF — до резерва dense. Приведены только gold-статьи на местах 6–10.", "",
        "| Кейс | Gold | Итог | Dense | BM25 | RRF |", "|---|---|---:|---:|---:|---:|",
    ]
    recoverable = []
    for case in data["case_details"]:
        for gold in case["gold"]:
            if gold["bucket"] == "ranks6_10":
                recoverable.append((case["case_id"], gold))
    for case_id, gold in sorted(recoverable, key=lambda pair: (int(pair[1]["article"].removeprefix("art.").split(".")[0]), pair[0])):
        rows.append(f"| `{case_id}` | {gold['article']} | {gold['final_rank']} | {gold['dense_rank']} | {gold['bm25_rank']} | {gold['rrf_rank']} |")
    rows += ["",
        "Статья 7 в этих четырёх случаях имеет dense-ранг 3–5, но BM25-ранг "
        "64–80; текущий резерв пропускает в первую пятёрку только dense №1. "
        "Для ст. 42, 31 и 14 сигнал часто обратный: BM25 ставит их на места 2–6, "
        "а dense — на 15–32. Это указывает на проблему совмещения двух каналов "
        "при ограничении в пять мест. В двух случаях ст. 42 имела RRF-ранг 5, "
        "но после вставки dense №1 опустилась на итоговое место 7.", "",
        "Для оценки следующего изменения разумно сравнить способы выбора пяти статей "
        "**из уже фиксированного top-10** и отслеживать, какие gold-статьи "
        "вытесняются при подъёме других. Потолок выше требует улучшать исходный "
        "набор top-10, прежде всего для ст. 8, 23 и части случаев ст. 7.", "",
        "## Предварительная проверка выбора двух мест после top-3", "",
        "Проверен один простой вариант: позиции 1–3 сохраняются; dense №1 остаётся "
        "в top-5; свободные места заполняются по `0.5/(30 + dense_rank) + "
        "1/(30 + BM25_rank)` среди статей того же top-10. Набор top-10 и метрики @10 "
        "не меняются. Ранги считаются по полным спискам dense и BM25.", "",
        "| Режим | Hit@5 | Recall@5 | NDCG@5 | All@5 |", "|---|---:|---:|---:|---:|",
        f"| Исходный | {actual['hit']}/139 | {actual['recall']:.4f} | {actual['ndcg']:.4f} | {actual['all']}/139 |",
        f"| Взвешенный выбор | {weighted['hit']}/139 | {weighted['recall']:.4f} | {weighted['ndcg']:.4f} | {weighted['all']}/139 |", "",
        f"В top-5 поднялись {len(data['weighted_fixed_top3']['gains'])} gold-статей "
        f"в разных кейсах; потерь {len(data['weighted_fixed_top3']['losses'])}. "
        "Выгрыш: ст. 42 — 3, ст. 31 — 2, ст. 14 — 1. Статья 7 в четырёх "
        "случаях по-прежнему остаётся ниже top-5. Правило и коэффициент "
        "выбраны после просмотра `dev`, поэтому это исследовательский результат; "
        "перед выбором метода нужна проверка по группам связанных кейсов, "
        "а `holdout` — только после фиксации метода.", "",
        "## Воспроизведение", "",
        "```bash", "./.venv/bin/python scripts/analyze_article_top5_headroom_dev.py", "```", "",
        f"SHA-256 запросов: `{data['input_sha256']['queries']}`; "
        f"исходного ранжирования: `{data['input_sha256']['rankings']}`. "
        "Покейсовые gold-ранги, позиции всех каналов и top-10 сохранены в "
        "`data/analysis/article_top5_headroom_dev.json`.", "",
    ]
    REPORT.write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    data = load_and_analyze()
    DETAILS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(data)
    print(f"wrote {DETAILS}\nwrote {REPORT}")


if __name__ == "__main__":
    main()
