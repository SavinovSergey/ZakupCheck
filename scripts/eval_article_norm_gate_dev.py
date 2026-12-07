#!/usr/bin/env python3
"""Dev-only check: does a concrete law chunk support a top-5 article promotion?"""

from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import article_metrics  # noqa: E402
from index.bm25 import Bm25Index, load_chunks, tokenize  # noqa: E402
from index.recall import article_key  # noqa: E402
from scripts.validate_article_top5_selection_dev import bm25_restricted_selection  # noqa: E402

QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
RANKINGS = ROOT / "data/analysis/article_dense_reserve_dev.json"
FUSION = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
BM25_VIEWS = ROOT / "data/analysis/article_bm25_query_views_dev.json"
CHUNKS = ROOT / "data/law/2026-08-04/chunks_structural_m700.jsonl"
CORRECTED_UNITS = ROOT / "data/law/2026-08-04/norm_units.jsonl"
FROZEN_UNITS = ROOT / "data/law/2026-08-04-frozen/norm_units.jsonl"
SCENARIOS = ROOT / "data/analysis/simple_scenario_dev_gold_v2.jsonl"
DETAILS = ROOT / "data/analysis/article_norm_gate_dev.json"
REPORT = ROOT / "evals/reports/article_norm_gate_dev.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adjusted_best_rank(global_tail_count: int, article_chunk_count: int, total_chunks: int) -> float:
    """-log10 chance that n random chunks include one in the top-r global ranks.

    This is a deterministic size correction, not a calibrated probability of relevance.
    """
    n, r, total = article_chunk_count, global_tail_count, total_chunks
    if not 1 <= r <= total or not 1 <= n <= total:
        raise ValueError("Invalid chunk count or rank")
    if total - r < n:
        return 0.0
    log_miss = sum(math.log1p(-r / (total - i)) for i in range(n))
    chance_hit = -math.expm1(log_miss)
    return -math.log10(chance_hit)


def query_view(row: dict, view: str) -> str:
    if view == "full":
        return row["blind_query"]
    if view in ("argument", "claim"):
        argument, separator, claim = row["blind_query"].partition("\nОспариваемое условие:")
        if not separator or not claim.strip():
            raise ValueError(f"Missing claim boundary: {row['case_id']}")
        return argument if view == "argument" else "Оспариваемое условие:" + claim
    raise ValueError(view)


def gold_norm_id(item: dict) -> str:
    if item.get("norm_id"):
        return item["norm_id"]
    value = f"44FZ:2026-08-04:art.{item['article']}"
    if item.get("part") is not None:
        value += f":ch.{item['part']}"
    if item.get("point") is not None:
        value += f":p.{item['point']}"
    return value


def supports_gold(chunk_norm_ids: list[str], gold_id: str) -> bool:
    if gold_id in chunk_norm_ids:
        return True
    # A child point may carry a part-level norm. A point-level norm needs its exact ID.
    if ":ch." in gold_id and ":p." not in gold_id:
        return any(norm_id.startswith(gold_id + ":p.") for norm_id in chunk_norm_ids)
    return False


def covered_chars(spans: list[tuple[int, int]], start: int, end: int) -> int:
    """Union coverage of a source norm's character interval."""
    coverage, right = 0, start
    for left, stop in sorted((max(start, a), min(end, b)) for a, b in spans):
        if stop <= right:
            continue
        coverage += stop - max(left, right)
        right = stop
    return coverage


def chunk_evidence(
    index: Bm25Index, by_article: dict[str, list[int]], query: str,
    articles: set[str], gold_ids: dict[str, list[str]], gold_units: dict[str, dict],
) -> dict:
    scores = index._bm25.get_scores(tokenize(query))
    total = len(scores)
    result = {}
    for article in sorted(articles):
        positions = by_article[article]
        best = min(positions, key=lambda i: (-float(scores[i]), i))
        value = float(scores[best])
        tail_count = int(sum(float(score) >= value - 1e-10 for score in scores))
        chunk = index.chunks[best]
        result[article] = {
            "raw_score": value,
            "size_adjusted_rank": adjusted_best_rank(tail_count, len(positions), total),
            "global_tail_count": tail_count,
            "article_chunk_count": len(positions),
            "best_chunk_id": chunk.chunk_id,
            "best_chunking": chunk.chunking,
            "best_norm_ids": chunk.norm_ids,
            "best_chunk_text": chunk.text,
        }
        article_order = sorted(positions, key=lambda i: (-float(scores[i]), i))
        for gold_id in gold_ids.get(article, []):
            matches = [(rank, i) for rank, i in enumerate(article_order, 1)
                       if supports_gold(index.chunks[i].norm_ids, gold_id)]
            result[article].setdefault("gold_norm_rank_diagnostic", {})[gold_id] = (
                matches[0][0] if matches else None
            )
            unit = gold_units.get(gold_id)
            if unit is None:
                result[article].setdefault("gold_norm_coverage_diagnostic", {})[gold_id] = None
                continue
            start, end = unit["char_start"], unit["char_end"]
            length = end - start
            if length <= 0:
                raise ValueError(f"Invalid gold source span: {gold_id}")
            spans = []
            full_rank = None
            first_coverage = 0.0
            for rank, i in matches:
                chunk = index.chunks[i]
                spans.append((chunk.char_start, chunk.char_end))
                fraction = covered_chars(spans, start, end) / length
                if len(spans) == 1:
                    first_coverage = fraction
                if fraction >= 1 and full_rank is None:
                    full_rank = rank
            result[article].setdefault("gold_norm_coverage_diagnostic", {})[gold_id] = {
                "first_chunk_fraction": first_coverage,
                "full_coverage_rank": full_rank,
                "max_reachable_fraction": covered_chars(spans, start, end) / length,
                "matching_chunk_count": len(matches),
            }
    return result


def aggregate(rows: list[dict], rankings: dict[str, list[str]]) -> dict:
    per_case = [article_metrics(row["gold_articles"], rankings[row["case_id"]], k=5) for row in rows]
    return {
        "hit": int(sum(item["hit"] for item in per_case)),
        "recall": statistics.mean(item["recall"] for item in per_case),
        "ndcg": statistics.mean(item["ndcg"] for item in per_case),
        "all": sum(item["recall"] == 1 for item in per_case),
    }


def apply_gate(baseline: list[str], conservative: list[str], pair: dict, view: str, signal: str) -> list[str]:
    if set(baseline[:5]) == set(conservative[:5]):
        return baseline
    added = next(iter(set(conservative[:5]) - set(baseline[:5])))
    removed = next(iter(set(baseline[:5]) - set(conservative[:5])))
    evidence = pair[view]
    if evidence[added][signal] > evidence[removed][signal]:
        return conservative
    return baseline


def corpus_drift(articles: set[str]) -> dict[str, dict[str, int]]:
    def load(path: Path) -> dict[str, str]:
        return {row["norm_id"]: row["text"] for row in
                (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)}

    corrected, frozen = load(CORRECTED_UNITS), load(FROZEN_UNITS)
    result = {}
    for article in sorted(articles):
        left = {key: value for key, value in corrected.items() if article_key(key) == article}
        right = {key: value for key, value in frozen.items() if article_key(key) == article}
        common = set(left) & set(right)
        result[article] = {
            "changed_text": sum(left[key] != right[key] for key in common),
            "corrected_only": len(set(left) - set(right)),
            "frozen_only": len(set(right) - set(left)),
        }
    return result


def render_report(result: dict) -> str:
    primary = result["adjudicated_137_metrics_at_5"]
    legacy = result["metrics_at_5"]
    pairs = result["pairs"]
    available = {pair["case_id"] for pair in pairs if pair["gold_scenario_available"]}
    accepted = result["accepted_case_ids"]
    gold_ranks_full = [rank for pair in pairs if pair.get("candidate_was_adjudicated_gold")
                       for rank in pair["full"][pair["candidate"]]
                       .get("gold_norm_rank_diagnostic", {}).values()]
    gold_ranks_text = ", ".join(str(rank) if rank is not None else "нет" for rank in gold_ranks_full)
    gold_best_hits = sum(rank == 1 for rank in gold_ranks_full)
    gold_beyond_10 = sum(rank is None or rank > 10 for rank in gold_ranks_full)
    full_coverage_ranks = [coverage["full_coverage_rank"]
                           for pair in pairs if pair.get("candidate_was_adjudicated_gold")
                           for coverage in pair["full"][pair["candidate"]]
                           .get("gold_norm_coverage_diagnostic", {}).values()]
    full_coverage_text = ", ".join(str(rank) if rank is not None else "нет"
                                   for rank in full_coverage_ranks)
    labels = [
        ("baseline", "Исходный top-5"),
        ("conservative", "BM25 статьи ≤3"),
        ("gate_full_size_adjusted_rank", "BM25 ≤3 + чанк, полный запрос, поправка на число чанков"),
        ("gate_full_raw_score", "BM25 ≤3 + чанк, полный запрос, сырой score"),
        ("gate_argument_size_adjusted_rank", "BM25 ≤3 + чанк, довод, поправка"),
        ("gate_argument_raw_score", "BM25 ≤3 + чанк, довод, сырой score"),
        ("gate_claim_size_adjusted_rank", "BM25 ≤3 + чанк, claim, поправка"),
        ("gate_claim_raw_score", "BM25 ≤3 + чанк, claim, сырой score"),
    ]
    lines = [
        "# Проверка сигнала конкретной нормы для top-5 статей · dev",
        "",
        "Цель: проверить, можно ли сократить число перестановок осторожного правила BM25 ≤3, "
        "потребовав подтверждения в структурном чанке закона. Рейтинг и состав top-10 статей, "
        "его первые три места и dense №1 фиксированы. Все оценки получены на `dev`; `holdout` не использовался.",
        "",
        "## Сначала: актуальность gold-разметки",
        "",
        "Замороженные запросы содержат 139 `dev`-кейсов. В более позднем "
        "`simple_scenario_dev_gold_v2.jsonl` осталось 137: два довода исключены после проверки решения ФАС "
        f"({', '.join('`' + case_id + '`' for case_id in result['excluded_from_adjudicated'])}). "
        f"Ещё в {len(result['gold_article_label_drift'])} кейсах изменён набор gold-статей. "
        "Поэтому основная таблица ниже пересчитана с поздней разметкой на 137 кейсах; "
        "ранги статей и тексты запросов оставлены без изменений. Старые 139-кейсовые числа "
        "приведены только для сверки с прежним отчётом.",
        "",
        "## Результат на 137 кейсах",
        "",
        "| Правило | Перестановок | Gold +/− | Hit@5 | Recall@5 | NDCG@5 | Все gold@5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in labels:
        measure = primary[key]
        if key == "baseline":
            changed, gains, losses = 0, 0, 0
        elif key == "conservative":
            changed = len(available)
            gains = sum(pair.get("candidate_was_adjudicated_gold", False) for pair in pairs)
            losses = sum(pair.get("displaced_was_adjudicated_gold", False) for pair in pairs)
        else:
            ids = set(accepted[key]) & available
            changed = len(ids)
            gains = sum(pair.get("candidate_was_adjudicated_gold", False)
                        for pair in pairs if pair["case_id"] in ids)
            losses = sum(pair.get("displaced_was_adjudicated_gold", False)
                         for pair in pairs if pair["case_id"] in ids)
        lines.append(
            f"| {label} | {changed} | {gains}/{losses} | {measure['hit']}/137 | "
            f"{measure['recall']:.4f} | {measure['ndcg']:.4f} | {measure['all']}/137 |"
        )
    lines.extend([
        "",
        "Чанк-сигнал: глобальный BM25Okapi (`k1=1.5`, `b=0.75`, `epsilon=0.25`) "
        "по 2102 структурным `m700`-чанкам. Для кандидата и вытесняемой статьи берётся лучший чанк. "
        "Дополнительное правило разрешает подъём, только если его score выше score вытесняемой статьи. "
        "Вариант с поправкой сравнивает `−log10(p)`, где `p` — доля случайных наборов из такого же числа чанков, "
        "содержащих хотя бы один чанк не ниже лучшего глобального ранга. Это эвристика поправки "
        "на число чанков, не оценка вероятности релевантности. `full` — полный довод + claim, "
        "`argument` — тот же довод без claim, `claim` — только оспариваемое условие.",
        "",
        "Поправка по полному запросу сохраняет 4 из 5 gold-подъёмов и сокращает перестановки "
        "с 35 до 24. Сырой BM25 по одному доводу сохраняет 5 из 5 при 25 перестановках, "
        "но не исправляет поиск точной нормы и зависит от разной длины статей. "
        "Порог и варианты просмотрены на `dev`, поэтому это диагностическое сравнение, а не независимая оценка.",
        "",
        "## Попадает ли в верх точная норма",
        "",
        "Локальный ранг первого чанка с gold ID внутри поднятой статьи (для нормы уровня части "
        "допустим её дочерний пункт; для пункта нужен точный ID). Ранг полного покрытия — "
        "позиция, до которой собраны все исходные символы нормы по интервалам чанков. "
        "Gold использован только при анализе после ранжирования.",
        "",
        "| Кейс | Статья | Gold-норма | Первый ID: полный запрос | Покрытие этим чанком | Полное покрытие: ранг | Первый ID: довод | Первый ID: claim |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for pair in pairs:
        if not pair.get("candidate_was_adjudicated_gold"):
            continue
        article = pair["candidate"]
        gold = pair["full"][article].get("gold_norm_rank_diagnostic", {})
        for norm_id, rank in gold.items():
            argument_rank = pair["argument"][article]["gold_norm_rank_diagnostic"][norm_id]
            claim_rank = pair["claim"][article]["gold_norm_rank_diagnostic"][norm_id]
            coverage = pair["full"][article]["gold_norm_coverage_diagnostic"][norm_id]
            lines.append(f"| `{pair['case_id']}` | {article} | `{norm_id}` | "
                         f"{rank or 'нет'} | {coverage['first_chunk_fraction']:.1%} | "
                         f"{coverage['full_coverage_rank'] or 'нет'} | "
                         f"{argument_rank or 'нет'} | {claim_rank or 'нет'} |")
    lines.extend([
        "",
        f"В {len(gold_ranks_full)} gold-подъёмах лучший BM25-чанк был gold-нормой "
        f"{gold_best_hits} раз. По полному запросу первый чанк с gold ID стоит на местах "
        f"{gold_ranks_text}; в {gold_beyond_10} случаях первый чанк с gold ID "
        "не войдёт даже в локальный top-10. "
        f"Для полного покрытия текста локальные ранги: {full_coverage_text}. "
        "Проверка опирается на интервалы исходного текста; она не оценивает достаточность "
        "контекста для юридического вывода. "
        "Сравнение лучших чанков нельзя считать надёжным подтверждением именно нужной нормы.",
        "",
        "Характерные промахи: для ст. 14 gold-ч. 1 формулирует общий национальный режим, "
        "а BM25 выбирает детализированный п. 1 ч. 2 о запрете закупок; "
        "для полного покрытия ч. 1 требуются три окна, последнее на ранге 28. "
        "Для ст. 42 gold-п. 1 ч. 2 — короткая отсылка к описанию объекта закупки "
        "(88 символов); выше него оказывается п. 3 ч. 2 о требованиях к заявке. "
        "Лексический максимум внутри статьи здесь не указывает на целевую норму.",
        "",
        "## Ограничения входов",
        "",
        "Статьи ранжировались по замороженному корпусу `2026-08-04-frozen`, а структурные `m700`-чанки "
        "построены по исправленному `2026-08-04`. У участвовавших в gold-подъёмах статей "
        "различия между корпусами:",
        "",
        "| Статья | Изменён текст у общих ID | Есть только в исправленном | Есть только в замороженном |",
        "|---|---:|---:|---:|",
    ])
    for article in ("art.14", "art.23", "art.31", "art.42"):
        drift = result["corpus_drift"][article]
        lines.append(f"| {article} | {drift['changed_text']} | {drift['corrected_only']} | {drift['frozen_only']} |")
    lines.extend([
        "",
        "Особенно важна ст. 31: у неё изменены нормы между этими версиями. "
        "Следующая проверка должна использовать один и тот же корпус на обоих этапах.",
        "",
        "Итог: осторожное правило BM25 статей ≤3 остаётся кандидатом для top-5. "
        "Простая проверка по максимальному BM25-чанку не подтвердила, что найден именно нужный пункт или часть; "
        "в рабочий pipeline её переносить рано. Для следующего шага нужен сигнал на уровне отдельных норм "
        "с оценкой их локального ранга и согласованной версией корпуса.",
        "",
        "## Воспроизведение",
        "",
        "```bash",
        "./.venv/bin/python scripts/eval_article_norm_gate_dev.py",
        "```",
        "",
        "Покейсовые кандидаты, лучший чанк, его текст и локальные ранги gold-норм сохранены в "
        "`data/analysis/article_norm_gate_dev.json`. SHA-256 входов:",
        "",
    ])
    for key, digest in result["input_sha256"].items():
        lines.append(f"- `{key}`: `{digest}`")
    lines.extend([
        "",
        f"Для сверки прежняя разметка 139 кейсов: baseline Hit@5 {legacy['baseline']['hit']}/139, "
        f"Recall@5 {legacy['baseline']['recall']:.4f}; BM25 ≤3 Hit@5 "
        f"{legacy['conservative']['hit']}/139, Recall@5 {legacy['conservative']['recall']:.4f}.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=CHUNKS)
    parser.add_argument("--units", type=Path, default=CORRECTED_UNITS)
    parser.add_argument("--details", type=Path, default=DETAILS)
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line]
    dev = sorted((row for row in rows if row["split"] == "dev"), key=lambda row: row["case_id"])
    saved = json.loads(RANKINGS.read_text(encoding="utf-8"))
    fusion = json.loads(FUSION.read_text(encoding="utf-8"))
    bm25 = json.loads(BM25_VIEWS.read_text(encoding="utf-8"))
    scenarios = {row["case_id"]: row for row in
                 (json.loads(line) for line in SCENARIOS.read_text(encoding="utf-8").splitlines() if line)}
    ids = {row["case_id"] for row in dev}
    if len(dev) != 139 or len(rows) != 189 or ids != set(saved["rankings"]):
        raise ValueError("Dev split/rankings differ from frozen 139 cases")
    if ids != set(fusion["cases"]) or ids != set(bm25["rankings"]):
        raise ValueError("Dense/BM25 ranking case IDs differ")
    if len(scenarios) != 137 or not set(scenarios) <= ids or len(ids - set(scenarios)) != 2:
        raise ValueError("Adjudicated 137-case gold set differs")
    for case_id, scenario in scenarios.items():
        target = scenario["target"]
        norm_articles = {str(item["article"]) for item in target["gold_norms"]}
        if norm_articles != set(target["gold_articles"]):
            raise ValueError(f"Gold article/norm labels disagree: {case_id}")
    if (sha256(QUERIES) != saved["queries_sha256"] or
            sha256(FUSION) != saved["frozen_sha256"] or
            sha256(BM25_VIEWS) != saved["bm25_views_sha256"]):
        raise ValueError("Article input fingerprints differ")

    chunks = load_chunks(args.chunks)
    index = Bm25Index(chunks)
    gold_units = {unit["norm_id"]: unit for unit in
                  (json.loads(line) for line in args.units.read_text(encoding="utf-8").splitlines() if line)}
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        articles = {article_key(norm_id) for norm_id in chunk.norm_ids}
        if len(articles) != 1:
            raise ValueError(f"Mixed-article chunk: {chunk.chunk_id}")
        by_article[next(iter(articles))].append(i)
    baseline, conservative = {}, {}
    pairs = {}
    for row in dev:
        case_id = row["case_id"]
        ranking = saved["rankings"][case_id]["new_3_1_tail5"]
        proposed = bm25_restricted_selection(
            ranking, fusion["cases"][case_id]["dense"],
            bm25["rankings"][case_id]["full_bm25"], cutoff=3, margin=0,
        )
        if ranking[:3] != proposed[:3] or set(ranking[:10]) != set(proposed[:10]):
            raise ValueError(f"Article ranking invariants broken: {case_id}")
        baseline[case_id], conservative[case_id] = ranking, proposed
        added = list(set(proposed[:5]) - set(ranking[:5]))
        removed = list(set(ranking[:5]) - set(proposed[:5]))
        if len(added) != len(removed):
            raise ValueError(f"Unbalanced membership change: {case_id}")
        if not added:
            continue
        if len(added) != 1:
            raise ValueError(f"Expected a single promotion: {case_id}")
        candidate, displaced = added[0], removed[0]
        pair = {
            "case_id": case_id,
            "candidate": candidate,
            "displaced": displaced,
            "candidate_was_frozen_gold": candidate in {f"art.{a}" for a in row["gold_articles"]},
            "displaced_was_frozen_gold": displaced in {f"art.{a}" for a in row["gold_articles"]},
            "article_rank_before": ranking.index(candidate) + 1,
            "article_rank_after": proposed.index(candidate) + 1,
            "gold_scenario_available": case_id in scenarios,
        }
        gold_ids = defaultdict(list)
        if case_id in scenarios:
            corrected_gold = scenarios[case_id]["target"]["gold_articles"]
            pair["gold_scenario_consistent"] = corrected_gold == row["gold_articles"]
            pair["candidate_was_adjudicated_gold"] = candidate in {f"art.{a}" for a in corrected_gold}
            pair["displaced_was_adjudicated_gold"] = displaced in {f"art.{a}" for a in corrected_gold}
            for item in scenarios[case_id]["target"]["gold_norms"]:
                if item.get("part") is None:
                    continue  # Article-level labels do not measure an exact part/point.
                norm_id = gold_norm_id(item)
                gold_ids[article_key(norm_id)].append(norm_id)
        if candidate not in by_article or displaced not in by_article:
            raise ValueError(f"Article has no structural chunks: {case_id}")
        for view in ("full", "argument", "claim"):
            pair[view] = chunk_evidence(
                index, by_article, query_view(row, view), {candidate, displaced}, gold_ids,
                gold_units,
            )
        pairs[case_id] = pair

    if len(pairs) != 37:
        raise ValueError(f"Expected 37 conservative promotions, found {len(pairs)}")
    methods = {
        "baseline": baseline,
        "conservative": conservative,
    }
    for view in ("full", "argument", "claim"):
        for signal in ("size_adjusted_rank", "raw_score"):
            name = f"gate_{view}_{signal}"
            methods[name] = {
                case_id: apply_gate(baseline[case_id], conservative[case_id], pairs[case_id], view, signal)
                if case_id in pairs else baseline[case_id]
                for case_id in baseline
            }
    metrics = {name: aggregate(dev, ranking) for name, ranking in methods.items()}
    adjudicated_dev = [dict(row, gold_articles=scenarios[row["case_id"]]["target"]["gold_articles"])
                       for row in dev if row["case_id"] in scenarios]
    adjudicated_metrics = {name: aggregate(adjudicated_dev, ranking) for name, ranking in methods.items()}
    accepted = {name: [case_id for case_id in pairs if
                       set(methods[name][case_id][:5]) != set(baseline[case_id][:5])]
                for name in methods if name.startswith("gate_")}
    for name in methods:
        if name == "baseline":
            continue
        if any(set(methods[name][case_id][:10]) != set(baseline[case_id][:10]) or
               methods[name][case_id][:3] != baseline[case_id][:3] for case_id in baseline):
            raise ValueError(f"Gate changed fixed top-3/top-10: {name}")
    if metrics["baseline"]["hit"] != 129 or abs(metrics["baseline"]["recall"] - 0.8621103117505996) > 1e-10:
        raise ValueError("Baseline article metrics no longer match frozen run")
    if metrics["conservative"]["hit"] != 132 or abs(metrics["conservative"]["recall"] - 0.8908872901678657) > 1e-10:
        raise ValueError("Conservative article metrics no longer match prior evaluation")

    output = {
        "input_sha256": {"queries": sha256(QUERIES), "article_rankings": sha256(RANKINGS),
                         "fusion": sha256(FUSION), "bm25_views": sha256(BM25_VIEWS),
                         "chunks_m700": sha256(args.chunks), "evaluated_norm_units": sha256(args.units),
                         "corrected_norm_units": sha256(CORRECTED_UNITS),
                         "frozen_norm_units": sha256(FROZEN_UNITS), "gold_scenarios": sha256(SCENARIOS)},
        "bm25_parameters": {"implementation": "rank_bm25.BM25Okapi", "k1": 1.5, "b": 0.75,
                            "epsilon": 0.25, "chunk_count": len(chunks)},
        "metrics_at_5": metrics,
        "adjudicated_137_metrics_at_5": adjudicated_metrics,
        "excluded_from_adjudicated": sorted(ids - set(scenarios)),
        "gold_article_label_drift": [
            {"case_id": row["case_id"], "frozen": row["gold_articles"],
             "adjudicated": scenarios[row["case_id"]]["target"]["gold_articles"]}
            for row in dev if row["case_id"] in scenarios and
            row["gold_articles"] != scenarios[row["case_id"]]["target"]["gold_articles"]
        ],
        "accepted_case_ids": accepted,
        "corpus_drift": corpus_drift({pair["candidate"] for pair in pairs.values()} |
                                     {pair["displaced"] for pair in pairs.values()}),
        "pairs": [pairs[case_id] for case_id in sorted(pairs)],
    }
    args.details.parent.mkdir(parents=True, exist_ok=True)
    args.details.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.skip_report:
        if args.chunks != CHUNKS or args.units != CORRECTED_UNITS:
            parser.error("The original report applies only to the corrected corpus")
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(render_report(output), encoding="utf-8")
    primary = adjudicated_metrics
    print(f"wrote {args.details}\n"
          f"137 adjudicated cases: Recall@5 "
          f"{primary['baseline']['recall']:.4f} → {primary['conservative']['recall']:.4f}; "
          f"chunk gate (full/size-adjusted) {primary['gate_full_size_adjusted_rank']['recall']:.4f}")


if __name__ == "__main__":
    main()
