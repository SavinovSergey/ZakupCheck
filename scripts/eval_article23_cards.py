#!/usr/bin/env python3
"""Dev-only ablations of the article-23 search representation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import ArticleCard, card_chunks, cards_fingerprint, rank_cards  # noqa: E402
from index.article_condition import article_metrics  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.eval_article7_thematic_cards import thematic_article7_cards  # noqa: E402
from scripts.eval_article7_verbatim import method_rankings  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, EDITION, atomic_json, eligible_rows, fingerprint, load_cards  # noqa: E402

ARTICLE = "art.23"
METHODS = ("summary.dense", "bm25", "rrf_summary_dense_bm25")
STAGES = (
    "baseline", "verbatim", "facet_dense", "facet_bm25", "facet_both",
    "verbatim_facet_dense", "verbatim_facet_bm25", "verbatim_facet_both",
)
FACET = (
    "Статья 23 44-ФЗ. Каталог товаров, работ, услуг (КТРУ). "
    "Выбор применимой позиции КТРУ при описании объекта закупки, "
    "использование характеристик позиции каталога и правил его применения. "
    "Конкретные правила применения каталога устанавливаются Правительством РФ."
)


def article23_variants(cards: list[ArticleCard], article: NormUnit) -> tuple[dict[str, list[ArticleCard]], ArticleCard]:
    """Change only the search representation; the statute and other cards stay fixed."""
    if article.level != "article" or article.article != "23" or article.is_repealed:
        raise ValueError("active article 23 required")
    old = [card for card in cards if card.article_id == ARTICLE]
    if len(old) != 1 or old[0].norm_id != article.norm_id:
        raise ValueError("one matching article-23 summary card required")
    verbatim = ArticleCard(ARTICLE, article.norm_id, "art.23:verbatim:0", "verbatim",
                           article.text, old[0].source_sha256)
    facet = ArticleCard(ARTICLE, article.norm_id, "art.23:retrieval-facet:ktru", "retrieval_facet",
                        FACET, old[0].source_sha256)
    return {
        "baseline": cards,
        "verbatim": [card for card in cards if card.article_id != ARTICLE] + [verbatim],
        "facet": [*cards, facet],
        "verbatim_facet": [card for card in cards if card.article_id != ARTICLE] + [verbatim, facet],
    }, facet


def summarize(rows: list[dict], rankings: dict, query_variant: str) -> dict:
    groups = [row["case_group_id"] for row in rows]
    result: dict = {"methods": {}, "target": {}, "gold_ranks": [], "transitions": {}}
    for method in METHODS:
        result["methods"][method] = {}
        for cutoff in (3, 5, 10):
            values = {stage: [article_metrics(row["gold_articles"],
                       rankings[f"{row['case_id']}:{query_variant}"][stage][method], k=cutoff)
                       for row in rows] for stage in STAGES}
            output = {stage: {"hit_count": int(sum(item["hit"] for item in sample)),
                              "recall": statistics.mean(item["recall"] for item in sample),
                              "ndcg": statistics.mean(item["ndcg"] for item in sample),
                              "all_hit_count": int(sum(item["recall"] == 1 for item in sample))}
                      for stage, sample in values.items()}
            if method == "rrf_summary_dense_bm25" and cutoff == 10:
                for stage in STAGES[1:]:
                    for metric in ("hit", "recall"):
                        ci = paired_group_bootstrap(
                            [x[metric] for x in values["baseline"]],
                            [x[metric] for x in values[stage]], groups,
                            samples=5000, seed=20261008,
                        )
                        output[stage][f"{metric}_delta_ci95"] = [ci.low, ci.high]
                for stage in STAGES[5:]:
                    for metric in ("hit", "recall"):
                        ci = paired_group_bootstrap(
                            [x[metric] for x in values["verbatim"]],
                            [x[metric] for x in values[stage]], groups,
                            samples=5000, seed=20261008,
                        )
                        output[stage][f"{metric}_vs_verbatim_ci95"] = [ci.low, ci.high]
            result["methods"][method][str(cutoff)] = output
    for method in METHODS:
        result["target"][method] = {}
        for cutoff in (3, 5, 10):
            result["target"][method][str(cutoff)] = {}
            for stage in STAGES:
                gold = [row for row in rows if "23" in row["gold_articles"]]
                non_gold = [row for row in rows if "23" not in row["gold_articles"]]
                def found(row: dict) -> bool:
                    return ARTICLE in rankings[f"{row['case_id']}:{query_variant}"][stage][method][:cutoff]
                result["target"][method][str(cutoff)][stage] = {
                    "gold": sum(map(found, gold)), "non_gold": sum(map(found, non_gold)),
                    "non_gold_groups": len({row["case_group_id"] for row in non_gold if found(row)}),
                }
    for row in rows:
        if "23" not in row["gold_articles"]:
            continue
        key = f"{row['case_id']}:{query_variant}"
        result["gold_ranks"].append({"case_id": row["case_id"], "group": row["case_group_id"]} | {
            method: {stage: rankings[key][stage][method].index(ARTICLE) + 1 for stage in STAGES}
            for method in METHODS
        })
    for stage in STAGES[1:]:
        changes = {"gold_added": [], "gold_lost": [], "other_gold_displaced_by_23": []}
        for row in rows:
            key = f"{row['case_id']}:{query_variant}"
            old = rankings[key]["baseline"]["rrf_summary_dense_bm25"][:10]
            new = rankings[key][stage]["rrf_summary_dense_bm25"][:10]
            gold = {f"art.{article}" for article in row["gold_articles"]}
            added = sorted(gold.intersection(new) - gold.intersection(old))
            lost = sorted(gold.intersection(old) - gold.intersection(new))
            if added:
                changes["gold_added"].append({"case_id": row["case_id"], "articles": added})
            if lost:
                changes["gold_lost"].append({"case_id": row["case_id"], "articles": lost})
            if ARTICLE not in gold and ARTICLE not in old and ARTICLE in new and lost:
                changes["other_gold_displaced_by_23"].append({"case_id": row["case_id"], "articles": lost})
        result["transitions"][stage] = changes
    return result


def report(summary: dict) -> str:
    lines = ["# Статья 23: исходный текст и узкая карточка КТРУ · dev", "",
             "Контролируемый эксперимент на 139 dev-кейсах. Baseline: статья 42 по секциям, прежняя f1 статьи 7, "
             "dense по смысловым карточкам и BM25 по структурным/смысловым карточкам; итоговый RRF k=30, 1:1. "
             "Запросы и gold не изменены; holdout не использовался. Новая карточка — только поисковая подсказка, не цитата нормы.", "",
             f"Карточка: {FACET}", "",
             f"Редакция `{summary['edition_id']}`; SHA корпуса `{summary['corpus_sha256']}`; модель `{DENSE_MODEL}`. "
             f"Текст статьи 23: {summary['article_chars']} символов; исходная сводка: {summary['summary_chars']} символов. "
             f"Усечение при 512 токенах: {summary['truncated']}. SHA карточек: `{summary['card_hashes']}`.", "",
             "`facet_dense` добавляет карточку только в dense, `facet_bm25` — только в BM25, `facet_both` — в оба. "
             "Варианты `verbatim_facet_*` делают то же самое поверх исходного текста статьи вместо сводки. "
             "Структурный BM25 при этом везде неизменен. При изменении BM25-корпуса меняется его статистика по всем карточкам.", ""]
    for variant in ("blind", "raw"):
        data = summary["variants"][variant]
        lines += [f"## {variant}", "",
                  "| Вариант | Hit@3 | Hit@5 | Hit@10 | Recall@10 | NDCG@10 | All-hit@10 | Ст. 23 gold / без gold @10 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for stage in STAGES:
            m = data["methods"]["rrf_summary_dense_bm25"]
            target = data["target"]["rrf_summary_dense_bm25"]["10"][stage]
            lines.append(f"| `{stage}` | {m['3'][stage]['hit_count']}/139 | {m['5'][stage]['hit_count']}/139 | "
                         f"{m['10'][stage]['hit_count']}/139 | {m['10'][stage]['recall']:.3f} | "
                         f"{m['10'][stage]['ndcg']:.3f} | {m['10'][stage]['all_hit_count']}/139 | "
                         f"{target['gold']}/4 · {target['non_gold']}/135 ({target['non_gold_groups']} групп) |")
        lines += ["", "### Исходный текст → исходный текст + КТРУ в dense: меньшие пороги", "",
                  "| Порог | Hit | Recall | NDCG |",
                  "|---|---:|---:|---:|"]
        for cutoff in (3, 5, 10):
            before = m[str(cutoff)]["verbatim"]
            after = m[str(cutoff)]["verbatim_facet_dense"]
            lines.append(f"| @{cutoff} | {before['hit_count']} → {after['hit_count']}/139 | "
                         f"{before['recall']:.4f} → {after['recall']:.4f} | "
                         f"{before['ndcg']:.4f} → {after['ndcg']:.4f} |")
        lines += ["", "### Статья 23: отдельные источники @10", "",
                  "| Метод | " + " | ".join(STAGES) + " |", "|---|" + "---:|" * len(STAGES)]
        for method in METHODS:
            cells = [data["target"][method]["10"][stage] for stage in STAGES]
            lines.append(f"| `{method}` | " + " | ".join(f"{x['gold']}/4 · {x['non_gold']}/135" for x in cells) + " |")
        if variant == "blind":
            lines += ["", "### Ранги статьи 23 в её gold-кейсах · dense / BM25 / RRF", "",
                      "| Кейс | " + " | ".join(STAGES) + " |", "|---|" + "---:|" * len(STAGES)]
            for row in data["gold_ranks"]:
                cells = [" / ".join(str(row[method][stage]) for method in METHODS) for stage in STAGES]
                lines.append(f"| `{row['case_id']}` | " + " | ".join(cells) + " |")
        lines.append("")
    blind = summary["variants"]["blind"]
    lines += ["## Изменения gold в итоговом top-10 · blind", ""]
    for stage in STAGES[1:]:
        t = blind["transitions"][stage]
        lines.append(f"- `{stage}`: добавлено {len(t['gold_added'])}, потеряно {len(t['gold_lost'])} gold-вхождений; "
                     f"вытеснено другой gold-статьи новым появлением ст. 23: {len(t['other_gold_displaced_by_23'])}.")
        for label in ("gold_added", "gold_lost", "other_gold_displaced_by_23"):
            lines.append("  - " + label + ": " + (", ".join(f"{x['case_id']} ({'/'.join(x['articles'])})" for x in t[label]) or "нет"))
    lines += ["", "95% парные group-bootstrap интервалы разницы с baseline (5000 повторов, seed=20261008):", ""]
    for stage in STAGES[1:]:
        item = blind["methods"]["rrf_summary_dense_bm25"]["10"][stage]
        lines.append(f"- `{stage}`: ΔHit@10 {item['hit_count'] - blind['methods']['rrf_summary_dense_bm25']['10']['baseline']['hit_count']:+d}/139, "
                     f"CI [{item['hit_delta_ci95'][0]:+.3f}, {item['hit_delta_ci95'][1]:+.3f}]; "
                     f"ΔRecall@10 {item['recall'] - blind['methods']['rrf_summary_dense_bm25']['10']['baseline']['recall']:+.3f}, "
                     f"CI [{item['recall_delta_ci95'][0]:+.3f}, {item['recall_delta_ci95'][1]:+.3f}].")
    lines += ["", "### Дополнительный парный контроль: карточка поверх verbatim", ""]
    for stage in STAGES[5:]:
        item = blind["methods"]["rrf_summary_dense_bm25"]["10"][stage]
        base = blind["methods"]["rrf_summary_dense_bm25"]["10"]["verbatim"]
        lines.append(f"- `{stage}` − `verbatim`: ΔHit@10 {item['hit_count'] - base['hit_count']:+d}/139, "
                     f"CI [{item['hit_vs_verbatim_ci95'][0]:+.3f}, {item['hit_vs_verbatim_ci95'][1]:+.3f}]; "
                     f"ΔRecall@10 {item['recall'] - base['recall']:+.3f}, "
                     f"CI [{item['recall_vs_verbatim_ci95'][0]:+.3f}, {item['recall_vs_verbatim_ci95'][1]:+.3f}].")
    lines += ["", "## Интерпретация новой комбинации", "",
              "Поверх полного текста ст. 23 КТРУ-карточка только в dense поднимает статью "
              "в двух дополнительных gold-кейсах: салфетки (RRF 12 → 8) и насосы (24 → 7). "
              "Кейс о коде панели/нацрежиме остаётся на 11-м месте; он относится к той же "
              "case_group_id, что и уже найденный довод о панели. По сравнению с `verbatim` "
              "общий Hit@10 остаётся 132/139, Recall@10 растёт 0.904 → 0.910, "
              "all-hit@10 118/139 → 120/139. Новых потерь gold относительно `verbatim` нет. "
              "Однако статья 23 появляется без своей gold-метки в 56/135 кейсах вместо 49/135; "
              "это риск лишнего подъёма, но не доказанный юридический false positive.", "",
              "Добавление той же карточки к BM25 поверх полного текста даёт Hit@10 131/139: "
              "новый подъём ст. 23 вытесняет gold-ст. 42 в кейсе `202600116297003546`. "
              "Поэтому для дальнейшей проверки предпочтителен именно `verbatim_facet_dense`, "
              "а не карточка в обоих источниках. Малый прирост Recall@10 на dev не доказывает "
              "обобщение: 95% group-bootstrap CI разницы с `verbatim` нужно читать вместе "
              "с малым числом независимых gold-групп ст. 23. Holdout пока не открывался.", ""]
    lines += ["", "Карточка сформулирована после анализа dev-ошибок, поэтому интервалы "
              "не являются внешней оценкой обобщения. Структурный BM25 и все остальные карточки неизменны.", ""]
    lines += ["", "Локальный trace (включая рейтинги и запросы): `data/analysis/article23_cards_dev.json`. "
              "Воспроизведение: `.venv/bin/python scripts/eval_article23_cards.py`; `--report-only` обновляет отчёт без модели.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--baseline-state", type=Path, default=ANALYSIS / "article_condition_v6_dev_state.json")
    parser.add_argument("--article42-trace", type=Path, default=ANALYSIS / "article42_sections_dev.json")
    parser.add_argument("--facets-trace", type=Path, default=ANALYSIS / "article7_facets_dev.json")
    parser.add_argument("--summaries", type=Path, default=ANALYSIS / "article_summaries_deepseek.jsonl")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article23_cards_dev.md")
    args = parser.parse_args()

    rows = eligible_rows(args.queries, "dev")
    if len(rows) != 139:
        raise ValueError("expected 139 dev cases")
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.baseline_state.read_text(encoding="utf-8"))
    if state["split"] != "dev" or state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("baseline fingerprint mismatch")
    trace42 = json.loads(args.article42_trace.read_text(encoding="utf-8"))
    previous = json.loads(args.facets_trace.read_text(encoding="utf-8"))
    units = [NormUnit.model_validate_json(line) for line in (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    article7 = next(u for u in units if u.level == "article" and u.article == "7" and not u.is_repealed)
    article23 = next(u for u in units if u.level == "article" and u.article == "23" and not u.is_repealed)
    base42 = replacement_cards(cards["summary"], units)
    if cards_fingerprint(base42) != trace42["fingerprint"]["modified_cards"]:
        raise ValueError("article-42 cards changed")
    baseline = thematic_article7_cards(base42, article7)[:len(base42) + 1]
    if cards_fingerprint(baseline) != previous["fingerprint"]["cards"]["f1"]:
        raise ValueError("article-7 f1 baseline changed")
    variants, facet = article23_variants(baseline, article23)
    identity = {"base": state["fingerprint"], "previous": previous["fingerprint"],
                "cards": {key: cards_fingerprint(value) for key, value in variants.items()},
                "model": DENSE_MODEL, "facet": FACET}
    if args.report_only:
        trace = json.loads(args.out.read_text(encoding="utf-8"))
        if trace["fingerprint"] != identity:
            raise ValueError("trace fingerprint mismatch")
    else:
        prior_trace = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else None
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        started = time.perf_counter()
        baseline_vectors = normalize(encoder.encode([c.text for c in baseline], prefix=""))
        replacements = [c for c in variants["verbatim"] if c.article_id == ARTICLE]
        verbatim_vector, facet_vector = normalize(encoder.encode([replacements[0].text, facet.text], prefix=""))
        vectors_by_id = dict(zip((c.card_id for c in baseline), baseline_vectors, strict=True))
        verbatim_vectors = np.stack([verbatim_vector if c.article_id == ARTICLE else vectors_by_id[c.card_id]
                                     for c in variants["verbatim"]])
        facet_vectors = np.concatenate((baseline_vectors, facet_vector[None, :]), axis=0)
        verbatim_facet_vectors = np.concatenate((verbatim_vectors, facet_vector[None, :]), axis=0)
        document_ms = (time.perf_counter() - started) * 1000
        bm25_baseline = Bm25Index(card_chunks(baseline, rows[0]["edition_id"]))
        bm25_verbatim = Bm25Index(card_chunks(variants["verbatim"], rows[0]["edition_id"]))
        bm25_facet = Bm25Index(card_chunks(variants["facet"], rows[0]["edition_id"]))
        bm25_verbatim_facet = Bm25Index(card_chunks(variants["verbatim_facet"], rows[0]["edition_id"]))
        keys = [f"{row['case_id']}:{variant}" for row in rows for variant in ("blind", "raw")]
        started = time.perf_counter()
        queries = [state["rows"][key]["query"] for key in keys]
        query_vectors = normalize(encoder.encode(queries, prefix=DENSE_QUERY_PREFIX))
        query_ms = (time.perf_counter() - started) * 1000
        rankings = {}
        for key, query, vector in zip(keys, queries, query_vectors, strict=True):
            structural = state["rows"][key]["rankings"]["structural.bm25"]
            tokens = tokenize(query)
            dense_base = rank_cards(baseline, baseline_vectors @ vector)
            dense_verbatim = rank_cards(variants["verbatim"], verbatim_vectors @ vector)
            dense_facet = rank_cards(variants["facet"], facet_vectors @ vector)
            dense_verbatim_facet = rank_cards(variants["verbatim_facet"], verbatim_facet_vectors @ vector)
            lexical_base = rank_cards(baseline, bm25_baseline._bm25.get_scores(tokens))
            lexical_verbatim = rank_cards(variants["verbatim"], bm25_verbatim._bm25.get_scores(tokens))
            lexical_facet = rank_cards(variants["facet"], bm25_facet._bm25.get_scores(tokens))
            lexical_verbatim_facet = rank_cards(variants["verbatim_facet"],
                                                 bm25_verbatim_facet._bm25.get_scores(tokens))
            rankings[key] = {
                "baseline": method_rankings(dense_base, lexical_base, structural),
                "verbatim": method_rankings(dense_verbatim, lexical_verbatim, structural),
                "facet_dense": method_rankings(dense_facet, lexical_base, structural),
                "facet_bm25": method_rankings(dense_base, lexical_facet, structural),
                "facet_both": method_rankings(dense_facet, lexical_facet, structural),
                "verbatim_facet_dense": method_rankings(dense_verbatim_facet, lexical_verbatim, structural),
                "verbatim_facet_bm25": method_rankings(dense_verbatim, lexical_verbatim_facet, structural),
                "verbatim_facet_both": method_rankings(dense_verbatim_facet, lexical_verbatim_facet, structural),
            }
            if rankings[key]["baseline"] != previous["rankings"][key]["f1"]:
                raise ValueError(f"baseline ranking mismatch: {key}")
            if prior_trace is not None and "verbatim_facet" not in prior_trace["fingerprint"].get("cards", {}):
                for old_stage in STAGES[:5]:
                    if rankings[key][old_stage] != prior_trace["rankings"][key][old_stage]:
                        raise ValueError(f"previous article-23 ranking mismatch: {key}, {old_stage}")
        trace = {"fingerprint": identity, "rankings": rankings,
                 "document_encode_ms": document_ms, "query_encode_ms": query_ms,
                 "truncated": encoder.truncated_count([replacements[0].text, facet.text])}
        atomic_json(args.out, trace)
    summary = {"edition_id": rows[0]["edition_id"], "corpus_sha256": state["fingerprint"]["corpus_sha256"],
               "card_hashes": identity["cards"], "article_chars": len(article23.text),
               "summary_chars": len(next(c.text for c in baseline if c.article_id == ARTICLE)),
               "truncated": trace["truncated"], "document_encode_ms": trace["document_encode_ms"],
               "query_encode_ms": trace["query_encode_ms"],
               "variants": {variant: summarize(rows, trace["rankings"], variant) for variant in ("blind", "raw")}}
    args.report.write_text(report(summary), encoding="utf-8")
    for variant in ("blind", "raw"):
        data = summary["variants"][variant]
        m = data["methods"]["rrf_summary_dense_bm25"]["10"]
        t = data["target"]["rrf_summary_dense_bm25"]["10"]
        print(variant, [(stage, m[stage]["hit_count"], round(m[stage]["recall"], 3),
                         t[stage]["gold"], t[stage]["non_gold"]) for stage in STAGES])


if __name__ == "__main__":
    main()
