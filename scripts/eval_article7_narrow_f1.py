#!/usr/bin/env python3
"""Dev-only, equal-card-count comparison of original and narrowed article-7 f1."""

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
from scripts.eval_article7_verbatim import ARTICLE, METHODS, method_rankings  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, EDITION, atomic_json, eligible_rows, fingerprint, load_cards  # noqa: E402


NARROW_F1 = (
    "В разных опубликованных частях извещения или его приложений одно и то же условие "
    "указано по-разному: различаются место или срок исполнения либо установлены "
    "взаимоисключающие правила приёмки. Из документов нельзя определить, какое из двух "
    "значений или правил действует."
)


def narrowed_card(old: ArticleCard) -> ArticleCard:
    if old.article_id != ARTICLE or old.kind != "retrieval_facet" or not old.card_id.endswith(":1"):
        raise ValueError("expected article-7 f1 retrieval card")
    return ArticleCard(
        article_id=old.article_id, norm_id=old.norm_id, card_id=old.card_id,
        kind=old.kind, text=f"Статья 7. Принципы открытости и прозрачности. {NARROW_F1}",
        source_sha256=old.source_sha256,
    )


def summarize(rows: list[dict], rankings: dict, query_variant: str) -> dict:
    groups = [row["case_group_id"] for row in rows]
    stages = ("none", "old_f1", "narrow_f1")
    output: dict = {"methods": {}, "article7": {}, "transitions": {}}
    for method in METHODS:
        output["methods"][method] = {}
        for k in (3, 5, 10):
            stage_metrics = {stage: [article_metrics(row["gold_articles"], rankings[f"{row['case_id']}:{query_variant}"][stage][method], k=k)
                                    for row in rows] for stage in stages}
            result = {stage: {"hit_count": int(sum(item["hit"] for item in values)),
                              "recall": statistics.mean(item["recall"] for item in values),
                              "ndcg": statistics.mean(item["ndcg"] for item in values)}
                      for stage, values in stage_metrics.items()}
            for metric in ("hit", "recall", "ndcg"):
                old = [item[metric] for item in stage_metrics["old_f1"]]
                new = [item[metric] for item in stage_metrics["narrow_f1"]]
                ci = paired_group_bootstrap(old, new, groups, samples=5000, seed=20261008)
                result[f"narrow_minus_old_{metric}_ci95"] = [ci.low, ci.high]
            output["methods"][method][str(k)] = result
    for k in (3, 5, 10):
        output["article7"][str(k)] = {}
        for stage in stages:
            present_gold = [row for row in rows if "7" in row["gold_articles"] and
                            ARTICLE in rankings[f"{row['case_id']}:{query_variant}"][stage]["rrf_summary_dense_bm25"][:k]]
            present_non_gold = [row for row in rows if "7" not in row["gold_articles"] and
                                ARTICLE in rankings[f"{row['case_id']}:{query_variant}"][stage]["rrf_summary_dense_bm25"][:k]]
            output["article7"][str(k)][stage] = {
                "gold": len(present_gold), "non_gold": len(present_non_gold),
                "non_gold_groups": len({row["case_group_id"] for row in present_non_gold}),
                "gold_case_ids": [row["case_id"] for row in present_gold],
                "non_gold_case_ids": [row["case_id"] for row in present_non_gold],
            }
    for stage in ("old_f1", "narrow_f1"):
        transitions = {"gold_added": [], "gold_lost": [], "other_gold_lost_when_art7_new": []}
        for row in rows:
            key = f"{row['case_id']}:{query_variant}"
            old = rankings[key]["none"]["rrf_summary_dense_bm25"][:10]
            new = rankings[key][stage]["rrf_summary_dense_bm25"][:10]
            gold = {f"art.{article}" for article in row["gold_articles"]}
            added = sorted(gold.intersection(new) - gold.intersection(old))
            lost = sorted(gold.intersection(old) - gold.intersection(new))
            if added:
                transitions["gold_added"].append({"case_id": row["case_id"], "articles": added})
            if lost:
                transitions["gold_lost"].append({"case_id": row["case_id"], "articles": lost})
            if ARTICLE not in gold and ARTICLE not in old and ARTICLE in new and lost:
                transitions["other_gold_lost_when_art7_new"].append({"case_id": row["case_id"], "articles": lost})
        output["transitions"][stage] = transitions
    output["gold_ranks"] = [{"case_id": row["case_id"]} | {
        method: {stage: rankings[f"{row['case_id']}:{query_variant}"][stage][method].index(ARTICLE) + 1
                 for stage in stages} for method in METHODS}
        for row in rows if "7" in row["gold_articles"]]
    return output


def markdown_report(summary: dict) -> str:
    lines = [
        "# Статья 7: уточнение f1 на dev", "",
        "Контролируемая проверка: baseline без f1, прежняя f1 и уточнённая f1. В последних двух вариантах ровно одна дополнительная карточка ст. 7. Другие карточки (включая секционные ст. 42), запросы и article-level RRF неизменны. Holdout не использовался.", "",
        "**Уточнённая карточка:** " + NARROW_F1, "",
        f"Редакция `{summary['edition_id']}`; корпус `{summary['corpus_sha256']}`; dense `{summary['dense_model']}`; SHA карточек baseline / старая f1 / новая f1: `{summary['card_hashes']['none']}` / `{summary['card_hashes']['old_f1']}` / `{summary['card_hashes']['narrow_f1']}`. Усечение новой карточки при 512 токенах: {summary['narrow_truncated']}. Время кодирования документов {summary['document_encode_ms']:.0f} мс, запросов {summary['query_encode_ms']:.0f} мс (не latency запроса).", "",
    ]
    for query_variant in ("blind", "raw"):
        data = summary["variants"][query_variant]
        lines += [f"## {query_variant} · {summary['n']} кейсов", "",
                  "| Рейтинг | Карточка | Hit@3 | Hit@5 | Hit@10 | Recall@10 | NDCG@10 | Ст. 7 при gold / без gold @10 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for method in METHODS:
            for stage in ("none", "old_f1", "narrow_f1"):
                m = data["methods"][method]
                a = data["article7"]["10"][stage] if method == "rrf_summary_dense_bm25" else None
                a_text = f"{a['gold']}/12 · {a['non_gold']}/127 ({a['non_gold_groups']} групп)" if a else "—"
                lines.append(f"| `{method}` | `{stage}` | {m['3'][stage]['hit_count']}/{summary['n']} | "
                             f"{m['5'][stage]['hit_count']}/{summary['n']} | {m['10'][stage]['hit_count']}/{summary['n']} | "
                             f"{m['10'][stage]['recall']:.3f} | {m['10'][stage]['ndcg']:.3f} | {a_text} |")
        rrf = data["methods"]["rrf_summary_dense_bm25"]
        lines += ["", "Парная разница узкая − прежняя f1, 95% group-bootstrap CI: "
                  f"Hit@10 [{rrf['10']['narrow_minus_old_hit_ci95'][0]:+.3f}, {rrf['10']['narrow_minus_old_hit_ci95'][1]:+.3f}]; "
                  f"Recall@10 [{rrf['10']['narrow_minus_old_recall_ci95'][0]:+.3f}, {rrf['10']['narrow_minus_old_recall_ci95'][1]:+.3f}].", ""]
    blind = summary["variants"]["blind"]
    lines += ["## Статья 7 · ранги в 12 gold-кейсах, blind", "",
              "| Кейс | Dense: нет → старая → узкая | BM25: нет → старая → узкая | RRF: нет → старая → узкая |",
              "|---|---:|---:|---:|"]
    for item in blind["gold_ranks"]:
        lines.append("| `" + item["case_id"] + "` | " + " | ".join(
            " → ".join(str(item[method][stage]) for stage in ("none", "old_f1", "narrow_f1"))
            for method in METHODS) + " |")
    lines += ["", "## Покейсовые изменения · blind/RRF", ""]
    for stage in ("old_f1", "narrow_f1"):
        t = blind["transitions"][stage]
        lines.append(f"- `{stage}`: новых gold-вхождений {len(t['gold_added'])}, потерь {len(t['gold_lost'])}; "
                     f"потерь другой gold-статьи при новом подъёме ст. 7: {len(t['other_gold_lost_when_art7_new'])}.")
        lines.append("  - Добавлены: " + (", ".join(f"{x['case_id']} ({'/'.join(x['articles'])})" for x in t["gold_added"]) or "нет"))
        lines.append("  - Потеряны: " + (", ".join(f"{x['case_id']} ({'/'.join(x['articles'])})" for x in t["gold_lost"]) or "нет"))
    old_extra = set(blind["article7"]["10"]["old_f1"]["non_gold_case_ids"])
    new_extra = set(blind["article7"]["10"]["narrow_f1"]["non_gold_case_ids"])
    lines += ["", f"Из прежних {len(old_extra)} появлений ст. 7 без gold остались {len(old_extra & new_extra)}; "
              f"исчезли {len(old_extra - new_extra)}, появились новые {len(new_extra - old_extra)}. "
              "Это прокси лишнего подъёма относительно gold, не доказательство юридической нерелевантности.", "",
              "## Вывод по dev/blind", "",
              "Сужение уменьшило число появлений ст. 7 вне gold с 16 до 11 (11 → 6 групп), но сократило gold-попадания ст. 7 с 5/12 до 3/12. "
              "Прежняя f1 поднимала четыре новых gold-кейса ст. 7 относительно baseline; узкая — только два. "
              "Потеряны кейс о порядке приёмки `202600114959013689` (RRF ранг 8 → 25) и один из кейсов о месте дорожных работ `202600125828001926` (10 → 11). "
              "В трёх дорожных кейсах старый dense выводил ст. 7 на ранг 1, а узкая карточка оставляет её на ранге 7; BM25 частично компенсирует это, но не всегда достаточно для RRF top-10.", "",
              "Общий RRF Hit@10 снизился с 130/139 до 129/139, Recall@10 с 0.892 до 0.887; NDCG@10 с 0.564 до 0.562. "
              "Доверительный интервал разности Recall@10 пересекает ноль. Узкая f1 убрала прежнюю потерю gold-ст. 8 и добавила gold-ст. 42 в другом кейсе, "
              "поэтому глобальная разница мала, но по целевой ст. 7 она явно хуже. Как замена прежней f1 она пока не подходит. "
              "Следующий проверяемый вариант — не ещё сильнее править текст карточки, а подтверждать противоречие по двум фрагментам документа одного атрибута и только затем усиливать ст. 7. "
              "Этот признак ещё не реализован; holdout не использовался.", "",
              "Покейсовые рейтинги и запросы сохранены только локально в gitignored `data/analysis/article7_narrow_f1_dev.json`. "
              "Воспроизведение: `.venv/bin/python scripts/eval_article7_narrow_f1.py`; `--report-only` пересобирает отчёт без модели.", ""]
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
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article7_narrow_f1_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article7_narrow_f1_dev.md")
    args = parser.parse_args()

    rows = eligible_rows(args.queries, "dev")
    if len(rows) != 139:
        raise ValueError("expected 139 dev rows")
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.baseline_state.read_text(encoding="utf-8"))
    if state["split"] != "dev" or state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("stale or non-dev baseline")
    article42 = json.loads(args.article42_trace.read_text(encoding="utf-8"))
    if article42["fingerprint"]["base"] != state["fingerprint"]:
        raise ValueError("article-42 trace mismatch")
    previous = json.loads(args.facets_trace.read_text(encoding="utf-8"))
    units = [NormUnit.model_validate_json(line) for line in (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    article7 = next(unit for unit in units if unit.level == "article" and unit.article == "7" and not unit.is_repealed)
    base_cards = replacement_cards(cards["summary"], units)
    if cards_fingerprint(base_cards) != article42["fingerprint"]["modified_cards"]:
        raise ValueError("article-42 cards changed")
    old_card = thematic_article7_cards(base_cards, article7)[len(base_cards)]
    new_card = narrowed_card(old_card)
    variants = {"none": base_cards, "old_f1": [*base_cards, old_card],
                "narrow_f1": [*base_cards, new_card]}
    hashes = {name: cards_fingerprint(value) for name, value in variants.items()}
    if hashes["none"] != previous["fingerprint"]["cards"]["none"] or hashes["old_f1"] != previous["fingerprint"]["cards"]["f1"]:
        raise ValueError("f1 baseline changed")
    identity = {"base": state["fingerprint"], "card_hashes": hashes,
                "model": DENSE_MODEL, "narrow_text": NARROW_F1}
    if args.report_only:
        trace = json.loads(args.out.read_text(encoding="utf-8"))
        if trace["fingerprint"] != identity:
            raise ValueError("trace fingerprint mismatch")
    else:
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        started = time.perf_counter()
        base_vectors = normalize(encoder.encode([card.text for card in base_cards], prefix=""))
        old_vector, new_vector = normalize(encoder.encode([old_card.text, new_card.text], prefix=""))
        document_ms = (time.perf_counter() - started) * 1000
        vectors = {"none": base_vectors,
                   "old_f1": np.concatenate((base_vectors, old_vector[None, :]), axis=0),
                   "narrow_f1": np.concatenate((base_vectors, new_vector[None, :]), axis=0)}
        bm25 = {name: Bm25Index(card_chunks(card_list, rows[0]["edition_id"]))
                for name, card_list in variants.items()}
        keys = [f"{row['case_id']}:{query_variant}" for row in rows for query_variant in ("blind", "raw")]
        started = time.perf_counter()
        query_vectors = normalize(encoder.encode([state["rows"][key]["query"] for key in keys], prefix=DENSE_QUERY_PREFIX))
        query_ms = (time.perf_counter() - started) * 1000
        outcomes = {}
        for key, vector in zip(keys, query_vectors, strict=True):
            query = state["rows"][key]["query"]
            structural = state["rows"][key]["rankings"]["structural.bm25"]
            scored = {}
            for name, card_list in variants.items():
                dense = rank_cards(card_list, vectors[name] @ vector)
                lexical = rank_cards(card_list, bm25[name]._bm25.get_scores(tokenize(query)))
                scored[name] = method_rankings(dense, lexical, structural)
            if scored["none"] != previous["rankings"][key]["none"] or scored["old_f1"] != previous["rankings"][key]["f1"]:
                raise ValueError(f"previous ranking mismatch: {key}")
            outcomes[key] = scored
        trace = {"fingerprint": identity, "document_encode_ms": document_ms,
                 "query_encode_ms": query_ms, "narrow_truncated": encoder.truncated_count([new_card.text]),
                 "rankings": outcomes}
        atomic_json(args.out, trace)
    summary = {"n": len(rows), "edition_id": rows[0]["edition_id"],
               "corpus_sha256": state["fingerprint"]["corpus_sha256"],
               "dense_model": DENSE_MODEL, "card_hashes": hashes,
               "document_encode_ms": trace["document_encode_ms"], "query_encode_ms": trace["query_encode_ms"],
               "narrow_truncated": trace["narrow_truncated"],
               "variants": {query_variant: summarize(rows, trace["rankings"], query_variant)
                            for query_variant in ("blind", "raw")}}
    args.report.write_text(markdown_report(summary), encoding="utf-8")
    for variant, data in summary["variants"].items():
        method = data["methods"]["rrf_summary_dense_bm25"]["10"]
        article = data["article7"]["10"]
        print(variant, "RRF Hit@10", [method[s]["hit_count"] for s in ("none", "old_f1", "narrow_f1")],
              "art7 gold/non-gold", [(article[s]["gold"], article[s]["non_gold"])
                                    for s in ("none", "old_f1", "narrow_f1")])


if __name__ == "__main__":
    main()
