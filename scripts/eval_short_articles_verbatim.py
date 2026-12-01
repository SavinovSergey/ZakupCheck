#!/usr/bin/env python3
"""Dev-only ablation: replace summaries of active articles under 1500 chars with source text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import ArticleCard, card_chunks, cards_fingerprint, rank_cards, source_hash  # noqa: E402
from index.article_condition import article_metrics  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.eval_article7_verbatim import METHODS, method_rankings  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, EDITION, atomic_json, eligible_rows, fingerprint, load_cards  # noqa: E402

THRESHOLD = 1500


def replace_short_summaries(cards: list[ArticleCard], units: list[NormUnit], *, threshold: int = THRESHOLD) -> tuple[list[ArticleCard], list[str]]:
    """One source-faithful card replaces one summary card for each short active article."""
    if threshold <= 0:
        raise ValueError("positive threshold required")
    short = {f"art.{unit.article}": unit for unit in units
             if unit.level == "article" and not unit.is_repealed and len(unit.text) < threshold}
    counts = {article: sum(card.article_id == article for card in cards) for article in short}
    if any(count != 1 for count in counts.values()):
        raise ValueError("each short article must have exactly one summary card")
    replaced = []
    for card in cards:
        if card.article_id not in short:
            replaced.append(card)
            continue
        unit = short[card.article_id]
        if card.source_sha256 != source_hash(unit):
            raise ValueError(f"source changed: {card.article_id}")
        replaced.append(ArticleCard(
            article_id=card.article_id, norm_id=unit.norm_id,
            card_id=f"{card.article_id}:verbatim:0", kind="verbatim",
            text=unit.text, source_sha256=card.source_sha256,
        ))
    return replaced, sorted(short)


def summarize(rows: list[dict], scored: dict[str, dict], variant: str, short_articles: list[str]) -> dict:
    output: dict = {"methods": {}, "gold_short_articles": {}, "case_transitions": {}}
    groups = [row["case_group_id"] for row in rows]
    for method in METHODS:
        output["methods"][method] = {}
        for k in (3, 5, 10):
            old = [article_metrics(row["gold_articles"], scored[f"{row['case_id']}:{variant}"]["baseline"][method], k=k) for row in rows]
            new = [article_metrics(row["gold_articles"], scored[f"{row['case_id']}:{variant}"]["verbatim"][method], k=k) for row in rows]
            ci = paired_group_bootstrap([value["hit"] for value in old], [value["hit"] for value in new], groups,
                                        samples=5000, seed=20261008)
            output["methods"][method][str(k)] = {
                stage: {metric: statistics.mean(value[metric] for value in values) for metric in ("hit", "recall", "ndcg")}
                | {"hit_count": int(sum(value["hit"] for value in values))}
                for stage, values in (("baseline", old), ("verbatim", new))
            } | {"hit_ci95_delta": [ci.low, ci.high]}
            if method == "rrf_summary_dense_bm25":
                output["case_transitions"][str(k)] = {
                    "win": sum(int(not a["hit"] and bool(b["hit"])) for a, b in zip(old, new, strict=True)),
                    "loss": sum(int(bool(a["hit"]) and not b["hit"]) for a, b in zip(old, new, strict=True)),
                }
    for article in short_articles:
        gold_rows = [row for row in rows if article.removeprefix("art.") in row["gold_articles"]]
        if not gold_rows:
            continue
        output["gold_short_articles"][article] = {"n": len(gold_rows)} | {
            method: {
                str(k): [sum(article in scored[f"{row['case_id']}:{variant}"][stage][method][:k] for row in gold_rows)
                         for stage in ("baseline", "verbatim")]
                for k in (3, 5, 10)
            }
            for method in METHODS
        }
    nongold = [article for article in short_articles if article not in output["gold_short_articles"]]
    output["never_gold_short_articles"] = len(nongold)
    output["never_gold_top10_occurrences"] = {
        stage: sum(article in scored[f"{row['case_id']}:{variant}"][stage]["rrf_summary_dense_bm25"][:10]
                   for row in rows for article in nongold)
        for stage in ("baseline", "verbatim")
    }
    output["short_article_top10_occurrences"] = {
        article: {
            stage: sum(article in scored[f"{row['case_id']}:{variant}"][stage]["rrf_summary_dense_bm25"][:10]
                       for row in rows)
            for stage in ("baseline", "verbatim")
        }
        for article in short_articles
    }
    return output


def markdown_report(summary: dict) -> str:
    lines = [
        "# Короткие статьи: исходный текст вместо сводок (dev)", "",
        "Контролируемая абляция на текущем baseline после подкарточек ст. 42: у всех действующих статей короче **1500 символов** одна summary-карточка заменена полным исходным текстом. Структурные карточки, запросы, модели и формулы RRF не менялись. Новые эмбеддинги созданы только для заменённых карточек; остальные эмбеддинги идентичны baseline. Holdout не открывался.", "",
        f"Статей: {len(summary['short_articles'])}/84; карточек: {summary['baseline_card_count']} → {summary['verbatim_card_count']}. Статьи: {', '.join(summary['short_articles'])}. В dev gold встречаются только {', '.join(summary['gold_short_articles'])}; остальные {len(summary['short_articles']) - len(summary['gold_short_articles'])} не имеют положительных кейсов. Выше 512 токенов после замены: {summary['over_512_tokens']} карточек.",
        f"Редакция `{summary['edition_id']}`, SHA-256 корпуса `{summary['corpus_sha256']}`; dense `{summary['dense_model']}`. Карточки baseline/verbatim: `{summary['baseline_cards_sha256']}` / `{summary['verbatim_cards_sha256']}`.", "",
    ]
    for variant, data in summary["variants"].items():
        lines.extend([
            f"## {variant} · 139 кейсов", "",
            "| Метод | Порог | Hit было → стало | Recall было → стало | NDCG было → стало | 95% CI ΔHit |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for method, by_k in data["methods"].items():
            for k in (3, 5, 10):
                row = by_k[str(k)]
                old, new = row["baseline"], row["verbatim"]
                low, high = row["hit_ci95_delta"]
                lines.append(
                    f"| `{method}` | @{k} | {old['hit_count']}/139 ({old['hit']:.3f}) → {new['hit_count']}/139 ({new['hit']:.3f}) | "
                    f"{old['recall']:.3f} → {new['recall']:.3f} | {old['ndcg']:.3f} → {new['ndcg']:.3f} | [{low:+.3f}, {high:+.3f}] |"
                )
        lines.extend(["", "### Gold-статьи из короткой группы в итоговом RRF", "",
                      "| Статья | Gold-кейсов | В top-3 | В top-5 | В top-10 |",
                      "|---|---:|---:|---:|---:|"])
        for article, values in data["gold_short_articles"].items():
            method = values["rrf_summary_dense_bm25"]
            fmt = lambda k: f"{method[str(k)][0]} → {method[str(k)][1]}"
            lines.append(f"| {article} | {values['n']} | {fmt(3)} | {fmt(5)} | {fmt(10)} |")
        transitions = data["case_transitions"]
        lines.extend([
            "", f"Переходы кейсового Hit RRF: @3 +{transitions['3']['win']}/−{transitions['3']['loss']}; @5 +{transitions['5']['win']}/−{transitions['5']['loss']}; @10 +{transitions['10']['win']}/−{transitions['10']['loss']}.",
            f"Число попаданий в top-10 RRF статей, не имеющих gold-кейсов в dev (из {data['never_gold_short_articles']} коротких статей; учитываются пары статья×кейс): {data['never_gold_top10_occurrences']['baseline']} → {data['never_gold_top10_occurrences']['verbatim']}. Это не false-positive rate: меток релевантности для них нет.", "",
        ])
        lines.extend(["Наиболее заметные изменения числа попаданий коротких статей в top-10 (все кейсы, независимо от gold):",
                      "", "| Статья | Было → стало |", "|---|---:|"])
        changes = sorted(data["short_article_top10_occurrences"].items(),
                         key=lambda item: (-abs(item[1]["verbatim"] - item[1]["baseline"]), item[0]))
        for article, counts in changes[:5]:
            lines.append(f"| {article} | {counts['baseline']} → {counts['verbatim']} |")
        lines.append("")
    lines.extend([
        "## Интерпретация", "",
        "Широкую замену сводок на исходный текст **не стоит принимать как новую конфигурацию**. На основной blind-оценке итоговый RRF сохранил Hit@10 = 126/139, но Recall@10 и NDCG@10 снизились. Hit@5 вырос на 2 кейса (95% group-bootstrap CI разницы включает ноль), Hit@3 снизился на 2. На raw Hit@10 снизился на 1, а Hit@3 — на 4 кейса; этот последний спад устойчив в рассчитанном интервале. Локальный выигрыш `summary.dense` на @5 не переносится на финальный RRF, поскольку BM25 и объединение рейтингов меняют порядок статей.",
        "",
        "Вероятный механизм — не недостаток длины как таковой, а смена относительного ранга коротких статей: например, на blind ст. 111 и 28 появляются в top-10 существенно чаще после перехода к исходному тексту, тогда как ст. 10 исчезает. Это может вытеснять другие статьи, но по имеющимся gold нельзя объявить такие попадания ошибочными. Вывод о качестве для 15 коротких статей без положительных меток в dev невозможен; ст. 7 и 8 тоже представлены лишь 12 и 6 gold-кейсами. Следующий эксперимент должен быть точечным и проверять источник изменения ранга, а не автоматически применять порог ко всем статьям.",
        "", "Воспроизведение: `.venv/bin/python scripts/eval_short_articles_verbatim.py`; агрегаты без модели — `--report-only`. Покейсовые рейтинги — только локально в `data/analysis/short_articles_verbatim_dev.json`.", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--baseline-state", type=Path, default=ANALYSIS / "article_condition_v6_dev_state.json")
    parser.add_argument("--article42-trace", type=Path, default=ANALYSIS / "article42_sections_dev.json")
    parser.add_argument("--summaries", type=Path, default=ANALYSIS / "article_summaries_deepseek.jsonl")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "short_articles_verbatim_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/short_articles_verbatim_dev.md")
    args = parser.parse_args()

    rows = eligible_rows(args.queries, "dev")
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.baseline_state.read_text(encoding="utf-8"))
    if state["split"] != "dev" or state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("stale or non-dev baseline state")
    previous = json.loads(args.article42_trace.read_text(encoding="utf-8"))
    if previous["fingerprint"]["base"] != state["fingerprint"]:
        raise ValueError("article-42 trace does not match current baseline")
    units = [NormUnit.model_validate_json(line) for line in (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    baseline_cards = replacement_cards(cards["summary"], units)
    if cards_fingerprint(baseline_cards) != previous["fingerprint"]["modified_cards"]:
        raise ValueError("article-42 cards changed since baseline experiment")
    updated_cards, short_articles = replace_short_summaries(baseline_cards, units)
    if len(short_articles) != 17:
        raise ValueError(f"short-article set changed: expected 17, found {len(short_articles)}")
    experiment_fingerprint = {
        "previous": previous["fingerprint"], "threshold_chars_exclusive": THRESHOLD,
        "baseline_cards": cards_fingerprint(baseline_cards),
        "verbatim_cards": cards_fingerprint(updated_cards), "dense_model": DENSE_MODEL,
    }
    if args.out.exists():
        trace = json.loads(args.out.read_text(encoding="utf-8"))
        if trace["fingerprint"] != experiment_fingerprint:
            raise ValueError("existing short-article trace has a different fingerprint")
    elif args.report_only:
        raise FileNotFoundError("report-only requires a matching local trace")
    else:
        trace = None

    if not args.report_only:
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        baseline_vectors = normalize(encoder.encode([card.text for card in baseline_cards], prefix=""))
        baseline_by_id = {card.card_id: vector for card, vector in zip(baseline_cards, baseline_vectors, strict=True)}
        replacement = [card for card in updated_cards if card.article_id in short_articles]
        replacement_vectors = normalize(encoder.encode([card.text for card in replacement], prefix=""))
        replacement_by_id = {card.card_id: vector for card, vector in zip(replacement, replacement_vectors, strict=True)}
        updated_vectors = np.stack([replacement_by_id[card.card_id] if card.article_id in short_articles
                                    else baseline_by_id[card.card_id] for card in updated_cards])
        over_limit = encoder.truncated_count([card.text for card in replacement])
        bm25_baseline = Bm25Index(card_chunks(baseline_cards, rows[0]["edition_id"]))
        bm25_updated = Bm25Index(card_chunks(updated_cards, rows[0]["edition_id"]))
        keys = [f"{row['case_id']}:{variant}" for row in rows for variant in ("blind", "raw")]
        queries = [state["rows"][key]["query"] for key in keys]
        query_vectors = normalize(encoder.encode(queries, prefix=DENSE_QUERY_PREFIX))
        outcomes = {}
        for key, query, vector in zip(keys, queries, query_vectors, strict=True):
            structural_bm25 = state["rows"][key]["rankings"]["structural.bm25"]
            pair = {}
            for label, card_list, vectors, lexical in (
                ("baseline", baseline_cards, baseline_vectors, bm25_baseline),
                ("verbatim", updated_cards, updated_vectors, bm25_updated),
            ):
                dense = rank_cards(card_list, vectors @ vector)
                bm25 = rank_cards(card_list, lexical._bm25.get_scores(tokenize(query)))
                pair[label] = method_rankings(dense, bm25, structural_bm25)
            if pair["baseline"] != previous["rows"][key]["new"]:
                raise ValueError(f"recomputed current baseline differs from saved article-42 trace: {key}")
            outcomes[key] = pair
        trace = {"fingerprint": experiment_fingerprint, "over_512_tokens": over_limit, "rows": outcomes}
        atomic_json(args.out, trace)

    variants = {variant: summarize(rows, trace["rows"], variant, short_articles) for variant in ("blind", "raw")}
    summary = {
        "edition_id": rows[0]["edition_id"], "corpus_sha256": state["fingerprint"]["corpus_sha256"],
        "dense_model": DENSE_MODEL, "short_articles": short_articles,
        "gold_short_articles": sorted(variants["blind"]["gold_short_articles"]),
        "baseline_card_count": len(baseline_cards), "verbatim_card_count": len(updated_cards),
        "baseline_cards_sha256": experiment_fingerprint["baseline_cards"],
        "verbatim_cards_sha256": experiment_fingerprint["verbatim_cards"],
        "over_512_tokens": trace["over_512_tokens"], "variants": variants,
    }
    args.report.write_text(markdown_report(summary), encoding="utf-8")
    for variant, data in variants.items():
        rrf = data["methods"]["rrf_summary_dense_bm25"]
        print(f"{variant}: RRF Hit@3 {rrf['3']['baseline']['hit_count']}→{rrf['3']['verbatim']['hit_count']}; "
              f"Hit@5 {rrf['5']['baseline']['hit_count']}→{rrf['5']['verbatim']['hit_count']}; "
              f"Hit@10 {rrf['10']['baseline']['hit_count']}→{rrf['10']['verbatim']['hit_count']}")


if __name__ == "__main__":
    main()
