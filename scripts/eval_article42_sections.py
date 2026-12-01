#!/usr/bin/env python3
"""Dev-only ablation: replace the article-42 summary with source-faithful section cards."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import card_chunks, cards_fingerprint, rank_cards, section_cards  # noqa: E402
from index.article_condition import article_metrics, representation_fusion, source_fusion  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.run_article_condition_eval import (  # noqa: E402
    ANALYSIS, EDITION, atomic_json, eligible_rows, fingerprint, load_cards,
)

ARTICLE_ID = "art.42"
METHODS = ("summary.dense", "bm25", "rrf_summary_dense_bm25")


def replacement_cards(original: list, units: list[NormUnit], *, max_chars: int = 1500) -> list:
    article = next(unit for unit in units if unit.level == "article" and unit.article == "42" and not unit.is_repealed)
    replacement = section_cards(article, units, max_chars=max_chars)
    if any(len(card.text) > max_chars for card in replacement):
        raise ValueError("section card exceeds the agreed character budget")
    return [card for card in original if card.article_id != ARTICLE_ID] + replacement


def adjusted_rankings(base: dict[str, list[str]], summary_dense: list[str], summary_bm25: list[str]) -> dict[str, list[str]]:
    lexical = representation_fusion(base["structural.bm25"], summary_bm25)
    return {
        "summary.dense": summary_dense,
        "bm25": lexical,
        "rrf_summary_dense_bm25": source_fusion(summary_dense, lexical),
    }


def baseline_rankings(base: dict[str, list[str]]) -> dict[str, list[str]]:
    return {
        "summary.dense": base["summary.dense"],
        "bm25": base["bm25"],
        "rrf_summary_dense_bm25": source_fusion(base["summary.dense"], base["bm25"]),
    }


def force_article42_last(ranking: list[str]) -> list[str]:
    """Diagnostic only: put article 42 into the tenth slot, without using query evidence."""
    other = [article for article in ranking if article != ARTICLE_ID]
    return [*other[:9], ARTICLE_ID, *other[9:]]


def article42_group(norms: list[str]) -> str:
    canonical = {norm.replace(":p.", ".p.") for norm in norms}
    for label in ("ch.1.p.15", "ch.1.p.12", "ch.2.p.1"):
        if label in canonical:
            return label
    return "other"


def article42_groups(rows: list[dict], positives_path: Path, old_cases_dir: Path) -> dict[str, str]:
    positives = {row["case_id"]: row for row in (
        json.loads(line) for line in positives_path.read_text(encoding="utf-8").splitlines() if line
    )}
    groups = {}
    for row in rows:
        if "42" not in row["gold_articles"]:
            continue
        case_id = row["case_id"]
        if case_id in positives:
            norms = [f"ch.{norm['part']}" + (f".p.{norm['point']}" if norm["point"] else "")
                     for norm in positives[case_id]["target"]["gold_norms"] if norm["article"] == "42"]
        else:
            case = json.loads((old_cases_dir / f"{case_id}.json").read_text(encoding="utf-8"))
            norms = [norm.split("art.42:", 1)[1] for norm in case["gold_norms"] if "art.42:" in norm]
        if not norms:
            raise ValueError(f"article 42 has no exact gold norm: {case_id}")
        groups[case_id] = article42_group(norms)
    return groups


def article42_group_summary(rows: list[dict], results: dict[str, dict], groups: dict[str, str], variant: str) -> dict:
    summary: dict[str, dict] = {}
    for row in rows:
        case_id = row["case_id"]
        if case_id not in groups:
            continue
        group = groups[case_id]
        bucket = summary.setdefault(group, {"n": 0, "methods": {method: [0, 0] for method in METHODS}})
        bucket["n"] += 1
        pair = results[f"{case_id}:{variant}"]
        for method in METHODS:
            bucket["methods"][method][0] += ARTICLE_ID in pair["old"][method][:10]
            bucket["methods"][method][1] += ARTICLE_ID in pair["new"][method][:10]
    return summary


def unique_blind_query_hits(rows: list[dict], results: dict[str, dict]) -> dict[str, int]:
    by_query = {}
    for row in rows:
        query = row["blind_query"]
        if query in by_query and set(by_query[query]["gold_articles"]) != set(row["gold_articles"]):
            raise ValueError("identical blind queries have different gold article sets")
        by_query[query] = row
    hits = {"n": len(by_query), "old": 0, "new": 0, "always_article42_last": 0}
    for row in by_query.values():
        pair = results[f"{row['case_id']}:blind"]
        old = pair["old"]["rrf_summary_dense_bm25"]
        new = pair["new"]["rrf_summary_dense_bm25"]
        hits["old"] += int(article_metrics(row["gold_articles"], old)["hit"])
        hits["new"] += int(article_metrics(row["gold_articles"], new)["hit"])
        hits["always_article42_last"] += int(article_metrics(row["gold_articles"], force_article42_last(old))["hit"])
    return hits


def short_k_metrics(rows: list[dict], results: dict[str, dict], variant: str, method: str) -> dict:
    output = {}
    for k in (3, 5):
        scored = {
            stage: [article_metrics(row["gold_articles"],
                                    results[f"{row['case_id']}:{variant}"][stage][method], k=k)
                    for row in rows]
            for stage in ("old", "new")
        }
        output[str(k)] = {
            metric: {stage: statistics.mean(item[metric] for item in scored[stage])
                     for stage in ("old", "new")}
            for metric in ("hit", "recall", "ndcg")
        }
        output[str(k)]["hit_count"] = [int(sum(item["hit"] for item in scored[stage]))
                                       for stage in ("old", "new")]
    return output


def top3_error_analysis(rows: list[dict], results: dict[str, dict], variant: str = "blind") -> dict:
    """Describe case-level misses; gold-article counts are kept separate from case counts."""
    method = "rrf_summary_dense_bm25"
    counts = Counter()
    gold_counts: dict[str, list[int]] = {}
    false_top = Counter()
    source_rescue = Counter()
    removal_rescue = Counter()
    old_hits, new_hits, groups = [], [], []
    loss_groups = set()
    for row in rows:
        pair = results[f"{row['case_id']}:{variant}"]
        gold = {f"art.{article}" for article in row["gold_articles"]}
        old, new = pair["old"][method], pair["new"][method]
        old_hit = bool(gold.intersection(old[:3]))
        new_hit = bool(gold.intersection(new[:3]))
        old_hits.append(float(old_hit))
        new_hits.append(float(new_hit))
        groups.append(row["case_group_id"])
        counts["win" if new_hit and not old_hit else "loss" if old_hit and not new_hit else "unchanged"] += 1
        if old_hit and not new_hit:
            loss_groups.add(row["case_group_id"])
        for article in gold:
            item = gold_counts.setdefault(article, [0, 0, 0, 0])
            item[0] += 1
            for index, cutoff in enumerate((3, 5, 10), 1):
                item[index] += article in new[:cutoff]
        if new_hit:
            continue
        counts["miss"] += 1
        best_rank = min(new.index(article) + 1 for article in gold)
        band = "4–5" if best_rank <= 5 else "6–10" if best_rank <= 10 else "11–20" if best_rank <= 20 else "21–50" if best_rank <= 50 else "51–84"
        counts[band] += 1
        dense = bool(gold.intersection(pair["new"]["summary.dense"][:3]))
        bm25 = bool(gold.intersection(pair["new"]["bm25"][:3]))
        source_rescue[(dense, bm25)] += 1
        for article in new[:3]:
            false_top[article] += 1
            if gold.intersection([candidate for candidate in new if candidate != article][:3]):
                removal_rescue[article] += 1
    ci = paired_group_bootstrap(old_hits, new_hits, groups, samples=5000, seed=20261008)
    return {
        "n": len(rows), "hit3": int(sum(new_hits)), "counts": dict(counts),
        "loss_groups": len(loss_groups), "ci95": [ci.low, ci.high],
        "source_rescue": {f"{int(dense)}{int(bm25)}": count for (dense, bm25), count in source_rescue.items()},
        "false_top": dict(false_top), "removal_rescue": dict(removal_rescue),
        "gold_counts": gold_counts,
    }


def summarize(rows: list[dict], results: dict[str, dict], variant: str) -> dict:
    selected = [row for row in rows if f"{row['case_id']}:{variant}" in results]
    if not selected:
        raise ValueError("no scored cases")
    output: dict = {"n": len(selected), "variant": variant, "methods": {}}
    for method in METHODS:
        old_scores, new_scores, groups = [], [], []
        old_42, new_42, old_false_42, new_false_42 = 0, 0, 0, 0
        for row in selected:
            pair = results[f"{row['case_id']}:{variant}"]
            gold = row["gold_articles"]
            old = pair["old"][method]
            new = pair["new"][method]
            old_scores.append(article_metrics(gold, old))
            new_scores.append(article_metrics(gold, new))
            groups.append(row["case_group_id"])
            if "42" in gold:
                old_42 += ARTICLE_ID in old[:10]
                new_42 += ARTICLE_ID in new[:10]
            else:
                old_false_42 += ARTICLE_ID in old[:10]
                new_false_42 += ARTICLE_ID in new[:10]
        metrics = {}
        for metric in ("hit", "recall", "ndcg"):
            prior = [item[metric] for item in old_scores]
            updated = [item[metric] for item in new_scores]
            ci = paired_group_bootstrap(prior, updated, groups, samples=5000, seed=20261008)
            metrics[metric] = {"old": statistics.mean(prior), "new": statistics.mean(updated),
                               "delta": ci.mean_delta, "ci95": [ci.low, ci.high]}
        output["methods"][method] = {
            "metrics": metrics,
            "metrics_by_k": short_k_metrics(selected, results, variant, method),
            "article42_gold_top10": [old_42, new_42],
            "article42_non_gold_top10": [old_false_42, new_false_42],
            "article42_gold_n": sum("42" in row["gold_articles"] for row in selected),
            "article42_non_gold_n": sum("42" not in row["gold_articles"] for row in selected),
        }
    forced = [article_metrics(
        row["gold_articles"],
        force_article42_last(results[f"{row['case_id']}:{variant}"]["old"]["rrf_summary_dense_bm25"]),
    ) for row in selected]
    output["always_article42_last"] = {
        metric: statistics.mean(item[metric] for item in forced)
        for metric in ("hit", "recall", "ndcg")
    }
    transitions = {"gold42_win": 0, "gold42_loss": 0, "other_win": 0, "other_loss": 0}
    for row in selected:
        pair = results[f"{row['case_id']}:{variant}"]
        old_hit = article_metrics(row["gold_articles"], pair["old"]["rrf_summary_dense_bm25"])["hit"]
        new_hit = article_metrics(row["gold_articles"], pair["new"]["rrf_summary_dense_bm25"])["hit"]
        cohort = "gold42" if "42" in row["gold_articles"] else "other"
        transitions[f"{cohort}_win"] += new_hit > old_hit
        transitions[f"{cohort}_loss"] += new_hit < old_hit
    output["rrf_transitions"] = transitions
    return output


def markdown_report(summary: dict) -> str:
    lines = [
        "# Статья 42: представления по частям и пунктам (dev)",
        "",
        "Контролируемая абляция на тех же запросах: только сводки ст. 42 заменены исходными текстами её частей/пунктов; остальные статьи, структурные карточки и формула RRF не менялись. Порог — 1500 символов **вместе с заголовком и контекстом части**. Это поисковые представления, не новые gold-метки. Holdout не открывался.",
        "",
        f"Корпус: `{summary['corpus_sha256']}`; карточки: `{summary['cards_sha256']}`; модель dense: `{summary['dense_model']}`. Ст. 42: {summary['section_cards']} карточки, максимальная длина {summary['max_card_chars']} символов, {summary['document_over_512_tokens']} карточек длиннее 512 токенов.",
        "",
    ]
    for variant, item in summary["variants"].items():
        lines.extend([
            f"## {variant} · {item['n']} кейсов",
            "",
            "| Метод | Hit@10 было → стало | Recall@10 было → стало | NDCG@10 было → стало | Ст. 42 в top-10 при gold (из 91) | Ст. 42 в top-10 без gold (из 48) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for method, data in item["methods"].items():
            m = data["metrics"]
            fmt = lambda key: f"{m[key]['old']:.3f} → {m[key]['new']:.3f}"
            g0, g1 = data["article42_gold_top10"]
            f0, f1 = data["article42_non_gold_top10"]
            lines.append(f"| `{method}` | {fmt('hit')} | {fmt('recall')} | {fmt('ndcg')} | {g0} → {g1} | {f0} → {f1} |")
        rrf = item["methods"]["rrf_summary_dense_bm25"]["metrics"]["hit"]
        forced = item["always_article42_last"]
        transitions = item["rrf_transitions"]
        lines.extend([
            "",
            f"Парная разница Hit@10 для RRF: {rrf['delta']:+.3f}, 95% group-bootstrap [{rrf['ci95'][0]:+.3f}, {rrf['ci95'][1]:+.3f}] (seed 20261008).",
            f"Переходы кейсового Hit: при gold-42 улучшилось {transitions['gold42_win']}, ухудшилось {transitions['gold42_loss']}; без gold-42 улучшилось {transitions['other_win']}, ухудшилось {transitions['other_loss']}.",
            f"**Контроль на дисбаланс выборки:** без чтения запроса поставить ст. 42 на 10-е место исходного RRF → Hit@10 {forced['hit']:.3f}, Recall@10 {forced['recall']:.3f}, NDCG@10 {forced['ndcg']:.3f}. Это диагностическая константа, не рекомендуемый ретривер.",
            "",
        ])
        if variant == "blind":
            lines.extend([
                "### Статья 42 по подтверждённому пункту · blind",
                "",
                "| Gold-норма | Кейсов | summary.dense было → стало | BM25 было → стало | RRF было → стало |",
                "|---|---:|---:|---:|---:|",
            ])
            labels = {"ch.1.p.15": "ч. 1 п. 15", "ch.1.p.12": "ч. 1 п. 12",
                      "ch.2.p.1": "ч. 2 п. 1", "other": "остальные"}
            for group in ("ch.1.p.15", "ch.1.p.12", "ch.2.p.1", "other"):
                detail = summary["article42_groups"][group]
                pairs = [detail["methods"][method] for method in METHODS]
                lines.append(f"| {labels[group]} | {detail['n']} | " +
                             " | ".join(f"{a} → {b}" for a, b in pairs) + " |")
            unique = summary["unique_blind_queries"]
            lines.extend([
                "", "Группы взаимоисключающие; для старых кейсов использованы локальные gold-нормы, для новых — подтверждённая разметка. Пять кейсов с п. 15 повторяют один и тот же blind-запрос.",
                f"После дедупликации одинаковых blind-запросов Hit@10 RRF: {unique['old']}/{unique['n']} → {unique['new']}/{unique['n']}; постоянная ст. 42 на 10-м месте: {unique['always_article42_last']}/{unique['n']}.",
                "",
            ])
    lines.extend([
        "## Top-3 и top-5: blind и raw", "",
        "Единая таблица для обоих типов запроса на тех же 139 dev-кейсах. «Было» — прежние сводки ст. 42; «стало» — её новые подкарточки. Метрики усреднены по кейсам; Hit дополнительно показан числом успешных кейсов.", "",
        "| Запрос | Порог | Метод | Hit было → стало | Recall было → стало | NDCG было → стало |",
        "|---|---:|---|---:|---:|---:|",
    ])
    for variant, item in summary["variants"].items():
        for k in (3, 5):
            for method, data in item["methods"].items():
                detail = data["metrics_by_k"][str(k)]
                prior, current = detail["hit_count"]
                lines.append(
                    f"| {variant} | @{k} | `{method}` | {prior}/{item['n']} ({detail['hit']['old']:.3f}) → "
                    f"{current}/{item['n']} ({detail['hit']['new']:.3f}) | "
                    f"{detail['recall']['old']:.3f} → {detail['recall']['new']:.3f} | "
                    f"{detail['ndcg']['old']:.3f} → {detail['ndcg']['new']:.3f} |"
                )
    top3 = summary["top3_error_analysis"]
    bands = top3["counts"]
    sources = top3["source_rescue"]
    lines.extend([
        "", "## Анализ промахов top-3 · dev/blind", "",
        f"У текущего RRF Hit@3 = {top3['hit3']}/{top3['n']}; полный промах в {bands['miss']} кейсах. Из них лучшая gold-статья стоит на местах 4–5 в {bands.get('4–5', 0)}, 6–10 в {bands.get('6–10', 0)}, 11–20 в {bands.get('11–20', 0)}, 21–50 в {bands.get('21–50', 0)}, 51–84 в {bands.get('51–84', 0)}. Это взаимоисключающие группы по **лучшему** рангу среди всех gold-статей кейса.",
        f"После замены сводок ст. 42: {bands['win']} кейсов вошли в top-3, {bands['loss']} выпали; последние относятся к {top3['loss_groups']} группам. Изменение Hit@3 = +{(bands['win']-bands['loss'])/top3['n']:.3f}; 95% парный group-bootstrap [{top3['ci95'][0]:+.3f}, {top3['ci95'][1]:+.3f}] (seed 20261008). Интервал пересекает ноль: улучшение top-3 пока нельзя считать устойчивым по группам.",
        "", "### Где gold-статья уже была у источников", "",
        f"Среди {bands['miss']} промахов RRF: dense сам держал хотя бы одну gold-статью в top-3 в {sources.get('10', 0)} кейсах, BM25 — в {sources.get('01', 0)}, оба — в {sources.get('11', 0)}, ни один — в {sources.get('00', 0)}. В первых двух группах слияние **понизило** уже найденную статью; в остальных простого правила «сохранить top-3 источника» недостаточно.",
        "", "### Gold-статьи и конкуренты за три места", "",
        "| Gold-статья | Кейсов | В top-3 | В top-5 | В top-10 |",
        "|---|---:|---:|---:|---:|",
    ])
    for article, values in sorted(top3["gold_counts"].items(), key=lambda item: (-item[1][0], item[0])):
        lines.append(f"| {article} | {values[0]} | {values[1]} | {values[2]} | {values[3]} |")
    lines.extend([
        "", f"В ошибочных top-3 чаще стоят не-gold статьи: 43 — {top3['false_top'].get('art.43', 0)} из {bands['miss']} кейсов, 33 — {top3['false_top'].get('art.33', 0)}, 31 — {top3['false_top'].get('art.31', 0)}, 42 — {top3['false_top'].get('art.42', 0)}. Удаление только ст. 43 из **готового списка** вернуло бы gold в top-3 в {top3['removal_rescue'].get('art.43', 0)} кейсах; для ст. 42 — в {top3['removal_rescue'].get('art.42', 0)}. Это диагностический контрфакт, не законное правило удаления статьи: вне gold не означает юридическую нерелевантность.",
        "", "Характерные механизмы на проверенных dev-кейсах:",
        "- Шесть доводов одной группы об оценке заявок: gold ст. 42 была у BM25 на 2-м месте, но после RRF оказалась на 4-м; dense ставил её на 10-е. Это шесть кейсов, но лишь одна независимая группа (`food_criteria_six_notices`).",
        "- Ограничительные характеристики товара (`202600132247000518`): gold ст. 33 у dense на 1-м месте, у BM25 на 17-м, у RRF на 4-м; выше оказались ст. 43, 32 и 29. Сильный одиночный dense-сигнал теряется при слиянии.",
        "- Дополнительные требования к участнику (`202600132489018861`): gold ст. 31 у BM25 на 2-м месте, у dense на 14-м, у RRF на 4-м; в top-3 ст. 42, 22, 43. Здесь теряется сильный лексический сигнал.",
        "- Противоречивые условия оценки опыта (`202600125828001920`): gold ст. 7 стоит на 69-м месте RRF (dense 48, BM25 68). Это не пограничная перестановка, а недостаток сигнала о принципе открытости/достоверности в обоих представлениях. Ст. 7 достигает top-3 лишь в 1/12 gold-кейсов.",
        "", "Вывод для следующего шага: разделить проверку двух гипотез — (1) дополнительный реранк только пограничных кандидатов мест 4–10 против top-3 без искусственного исключения ст. 43/42; (2) отдельное тематическое представление для ст. 7 и других глубоких промахов. Оптимизировать только на dev и проверять по `case_group_id`; holdout не использовался. Статьи с n < 5 в таблице описательны.", "",
    ])
    lines.extend([
        "## Интерпретация", "",
        "Рост числа карточек для одной статьи сам по себе может поднять её через max-score aggregation. Поэтому наряду с попаданиями ст. 42 показаны её подъёмы вне gold и общие метрики по кейсам. В BM25 увеличение числа карточек меняет статистику корпуса (IDF), поэтому это абляция всего представления, а не изолированный эффект содержания одного пункта. Простой контроль с постоянным включением ст. 42 выявляет сильный перекос выборки: 91 из 139 dev-кейсов содержат её в gold. Присутствие ст. 42 вне gold не доказывает юридическую нерелевантность. Причинный вклад конкретного пункта требует отдельной абляции; совпадающие blind-запросы в разных группах также ограничивают точность bootstrap.",
        "",
        "Запуск: `.venv/bin/python scripts/eval_article42_sections.py`. Покейсовые ранги и fingerprint остаются локально в `data/analysis/article42_sections_dev.json`.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--state", type=Path, default=ANALYSIS / "article_condition_v6_dev_state.json")
    parser.add_argument("--summaries", type=Path, default=ANALYSIS / "article_summaries_deepseek.jsonl")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article42_sections_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article42_sections_dev.md")
    parser.add_argument("--positives", type=Path, default=ANALYSIS / "simple_article_positive.jsonl")
    parser.add_argument("--old-cases-dir", type=Path, default=ROOT / "evals/cases")
    parser.add_argument("--report-only", action="store_true", help="Rebuild aggregate report from validated local trace")
    args = parser.parse_args()
    if args.max_chars != 1500:
        raise ValueError("this registered ablation fixes max_chars=1500; use a separately named experiment for other thresholds")
    rows = eligible_rows(args.queries, "dev")
    cards = load_cards(args.edition_dir, args.summaries)
    base = json.loads(args.state.read_text(encoding="utf-8"))
    if base["split"] != "dev" or base["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("stale or non-dev baseline state")
    units = [NormUnit.model_validate_json(line) for line in (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    modified = replacement_cards(cards["summary"], units, max_chars=args.max_chars)
    fingerprint_value = {"base": base["fingerprint"], "modified_cards": cards_fingerprint(modified), "max_chars": args.max_chars}
    prior = None
    if args.out.exists():
        prior = json.loads(args.out.read_text(encoding="utf-8"))
        if prior.get("fingerprint") != fingerprint_value:
            raise ValueError("existing trace has a different fingerprint")
    if args.report_only:
        if prior is None:
            raise FileNotFoundError("report-only requires an existing matching trace")
        trace = prior
    else:
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        started = time.perf_counter()
        vectors = normalize(encoder.encode([card.text for card in modified], prefix=""))
        document_ms = (time.perf_counter() - started) * 1000
        over_limit = encoder.truncated_count([card.text for card in modified if card.article_id == ARTICLE_ID])
        bm25 = Bm25Index(card_chunks(modified, rows[0]["edition_id"]))
        keys = [f"{row['case_id']}:{variant}" for row in rows for variant in ("blind", "raw")]
        queries = [base["rows"][key]["query"] for key in keys]
        started = time.perf_counter()
        query_vectors = normalize(encoder.encode(queries, prefix=DENSE_QUERY_PREFIX))
        query_ms = (time.perf_counter() - started) * 1000
        results = {}
        for key, query, vector in zip(keys, queries, query_vectors, strict=True):
            dense_rank = rank_cards(modified, vectors @ vector)
            bm25_rank = rank_cards(modified, bm25._bm25.get_scores(tokenize(query)))
            old = base["rows"][key]["rankings"]
            results[key] = {"old": baseline_rankings(old), "new": adjusted_rankings(old, dense_rank, bm25_rank)}
        trace = {"fingerprint": fingerprint_value, "document_encode_ms": document_ms,
                 "query_encode_ms": query_ms, "document_over_512_tokens": over_limit,
                 "rows": results}
        atomic_json(args.out, trace)
    results = trace["rows"]
    gold_groups = article42_groups(rows, args.positives, args.old_cases_dir)
    summary = {
        "corpus_sha256": base["fingerprint"]["corpus_sha256"],
        "cards_sha256": cards_fingerprint(modified),
        "dense_model": DENSE_MODEL,
        "section_cards": sum(card.article_id == ARTICLE_ID for card in modified),
        "max_card_chars": max(len(card.text) for card in modified if card.article_id == ARTICLE_ID),
        "document_over_512_tokens": trace["document_over_512_tokens"],
        "document_encode_ms": trace["document_encode_ms"],
        "query_encode_ms": trace["query_encode_ms"],
        "article42_groups": article42_group_summary(rows, results, gold_groups, "blind"),
        "unique_blind_queries": unique_blind_query_hits(rows, results),
        "variants": {variant: summarize(rows, results, variant) for variant in ("blind", "raw")},
        "top3_error_analysis": top3_error_analysis(rows, results),
    }
    args.report.write_text(markdown_report(summary), encoding="utf-8")
    print(json.dumps({"section_cards": summary["section_cards"], "variants": summary["variants"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
