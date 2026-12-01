#!/usr/bin/env python3
"""Dev-only ablation: use the full, short article 7 instead of its summary card."""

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

from index.article_cards import ArticleCard, active_articles, card_chunks, cards_fingerprint, rank_cards  # noqa: E402
from index.article_condition import article_metrics, representation_fusion, source_fusion  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, EDITION, atomic_json, eligible_rows, fingerprint, load_cards  # noqa: E402

METHODS = ("summary.dense", "bm25", "rrf_summary_dense_bm25")
ARTICLE = "art.7"


def verbatim_article7_card(summary_cards: list[ArticleCard], article: NormUnit) -> list[ArticleCard]:
    """Replace only article 7's summary representation; structural cards stay fixed."""
    if article.level != "article" or article.article != "7" or article.is_repealed:
        raise ValueError("active article 7 required")
    old = [card for card in summary_cards if card.article_id == ARTICLE]
    if len(old) != 1:
        raise ValueError(f"expected one article-7 summary card, found {len(old)}")
    new = ArticleCard(
        article_id=ARTICLE, norm_id=article.norm_id, card_id="art.7:verbatim:0",
        kind="verbatim", text=article.text, source_sha256=old[0].source_sha256,
    )
    return [card for card in summary_cards if card.article_id != ARTICLE] + [new]


def method_rankings(summary_dense: list[str], summary_bm25: list[str], structural_bm25: list[str]) -> dict[str, list[str]]:
    bm25 = representation_fusion(structural_bm25, summary_bm25)
    return {"summary.dense": summary_dense, "bm25": bm25,
            "rrf_summary_dense_bm25": source_fusion(summary_dense, bm25)}


def metrics_summary(rows: list[dict], scored: dict[str, dict], variant: str) -> dict:
    output: dict = {"methods": {}, "article7": {}}
    for method in METHODS:
        data = {}
        for k in (3, 5, 10):
            values = {stage: [article_metrics(row["gold_articles"], scored[f"{row['case_id']}:{variant}"][stage][method], k=k)
                              for row in rows] for stage in ("baseline", "verbatim")}
            groups = [row["case_group_id"] for row in rows]
            interval = paired_group_bootstrap(
                [value["hit"] for value in values["baseline"]],
                [value["hit"] for value in values["verbatim"]], groups,
                samples=5000, seed=20261008,
            )
            data[str(k)] = {
                stage: {metric: statistics.mean(value[metric] for value in values[stage]) for metric in ("hit", "recall", "ndcg")}
                | {"hit_count": int(sum(value["hit"] for value in values[stage]))}
                for stage in ("baseline", "verbatim")
            }
            data[str(k)]["hit_ci95_delta"] = [interval.low, interval.high]
        output["methods"][method] = data
    for k in (3, 5, 10):
        gold_rows = [row for row in rows if "7" in row["gold_articles"]]
        non_gold_rows = [row for row in rows if "7" not in row["gold_articles"]]
        output["article7"][str(k)] = {
            stage: {
                "gold": sum(ARTICLE in scored[f"{row['case_id']}:{variant}"][stage]["rrf_summary_dense_bm25"][:k] for row in gold_rows),
                "non_gold": sum(ARTICLE in scored[f"{row['case_id']}:{variant}"][stage]["rrf_summary_dense_bm25"][:k] for row in non_gold_rows),
            }
            for stage in ("baseline", "verbatim")
        }
    output["article7_gold_n"] = len([row for row in rows if "7" in row["gold_articles"]])
    output["article7_non_gold_n"] = len(rows) - output["article7_gold_n"]
    output["article7_gold_ranks"] = [
        {"case_id": row["case_id"]} | {
            method: [scored[f"{row['case_id']}:{variant}"][stage][method].index(ARTICLE) + 1
                     for stage in ("baseline", "verbatim")]
            for method in METHODS
        }
        for row in rows if "7" in row["gold_articles"]
    ]
    return output


def markdown_report(summary: dict) -> str:
    lines = [
        "# Статья 7: исходный текст вместо сводки (dev)", "",
        "Контролируемая абляция: от текущей конфигурации со структурными карточками и подкарточками ст. 42 изменено **только summary-представление ст. 7**. Вместо единственной сводки поставлен полный текст действующей ст. 7. Запросы и структурные карточки не менялись; holdout не открывался.", "",
        f"Редакция: `{summary['edition_id']}`; SHA-256 корпуса: `{summary['corpus_sha256']}`; dense: `{summary['dense_model']}`. Исходный текст ст. 7: {summary['article7_chars']} символов; сводка: {summary['article7_summary_chars']} символа; новый текст длиннее 512 токенов: {summary['article7_over_512_tokens']}.",
        f"Карточки baseline/verbatim: `{summary['baseline_cards_sha256']}` / `{summary['verbatim_cards_sha256']}`. Время повторного кодирования документов: {summary['document_encode_ms']:.0f} мс, запросов: {summary['query_encode_ms']:.0f} мс; это время эксперимента, не latency одного поискового запроса.", "",
    ]
    for variant, data in summary["variants"].items():
        lines.extend([
            f"## {variant} · 139 кейсов", "",
            "| Метод | Порог | Hit было → стало | Recall было → стало | NDCG было → стало | 95% CI ΔHit |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for method, metrics in data["methods"].items():
            for k in (3, 5, 10):
                row = metrics[str(k)]
                old, new = row["baseline"], row["verbatim"]
                low, high = row["hit_ci95_delta"]
                lines.append(
                    f"| `{method}` | @{k} | {old['hit_count']}/139 ({old['hit']:.3f}) → {new['hit_count']}/139 ({new['hit']:.3f}) | "
                    f"{old['recall']:.3f} → {new['recall']:.3f} | {old['ndcg']:.3f} → {new['ndcg']:.3f} | [{low:+.3f}, {high:+.3f}] |"
                )
        lines.extend(["", "### Место статьи 7 в итоговом RRF", "",
                      "| Порог | При gold ст. 7 (из 12) | Без gold ст. 7 (из 127) |",
                      "|---|---:|---:|"])
        for k in (3, 5, 10):
            row = data["article7"][str(k)]
            lines.append(f"| @{k} | {row['baseline']['gold']} → {row['verbatim']['gold']} | "
                         f"{row['baseline']['non_gold']} → {row['verbatim']['non_gold']} |")
        lines.append("")
        if variant == "blind":
            lines.extend([
                "### Ранги ст. 7 в её 12 gold-кейсах · blind", "",
                "| Кейс | Dense | BM25 | RRF |", "|---|---:|---:|---:|",
            ])
            for row in data["article7_gold_ranks"]:
                cells = [f"{row[method][0]} → {row[method][1]}" for method in METHODS]
                lines.append(f"| `{row['case_id']}` | " + " | ".join(cells) + " |")
            lines.append("")
    lines.extend([
        "## Интерпретация", "",
        "На dev/blind исходный текст поднимает ст. 7 у BM25 в 9/12 gold-кейсах, но у dense она опускается в 10/12. Медианный ранг ст. 7 у итогового RRF улучшается с 60 до 27,5, однако в top-10 по-прежнему остаётся 1/12; единственный top-3 gold-попадание по ст. 7 смещается с 2-го на 6-е место (raw: на 4-е). Общий кейсовый Hit@3/@5/@10 RRF не меняется, потому что у этого многонормного кейса в top-3 остаётся другая gold-статья.",
        "", "Сводка ст. 7 уже близка к полному оригиналу по смыслу: оба текста содержат положения о свободном доступе, размещении информации в ЕИС и её полноте/достоверности. Поэтому простое возвращение исходной формулировки помогает лексическому совпадению, но не добавляет отдельного сигнала для косвенно сформулированных доводов. Замена одной карточки также меняет статистику BM25-корпуса, так что его сдвиги нельзя целиком приписать новым словам.",
        "", "Вывод: не принимать эту замену как улучшение текущего retriever. Следующая проверка — адресные тематические представления ст. 7 (например, несоответствие или неполнота сведений ЕИС), а не ещё одно общее перефразирование. Оптимизировать только на dev; holdout не использовался. Счётчик «без gold» означает отсутствие ст. 7 в подтверждённом наборе кейса, а не доказательство её юридической нерелевантности.",
        "", "Воспроизведение: `.venv/bin/python scripts/eval_article7_verbatim.py`. Покейсовые ранги сохранены только локально в `data/analysis/article7_verbatim_dev.json`; `--report-only` пересобирает агрегаты без модели.", "",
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
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article7_verbatim_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article7_verbatim_dev.md")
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
    article7 = next(unit for unit in units if unit.level == "article" and unit.article == "7" and not unit.is_repealed)
    current_cards = replacement_cards(cards["summary"], units)
    if cards_fingerprint(current_cards) != previous["fingerprint"]["modified_cards"]:
        raise ValueError("article-42 cards changed since baseline experiment")
    updated_cards = verbatim_article7_card(current_cards, article7)
    experiment_fingerprint = {
        "previous": previous["fingerprint"],
        "baseline_cards": cards_fingerprint(current_cards),
        "verbatim_cards": cards_fingerprint(updated_cards),
        "dense_model": DENSE_MODEL,
    }
    if args.out.exists():
        trace = json.loads(args.out.read_text(encoding="utf-8"))
        if trace["fingerprint"] != experiment_fingerprint:
            raise ValueError("existing article-7 trace has a different fingerprint")
    elif args.report_only:
        raise FileNotFoundError("report-only requires a matching local trace")
    else:
        trace = None

    if not args.report_only:
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        started = time.perf_counter()
        current_vectors = normalize(encoder.encode([card.text for card in current_cards], prefix=""))
        # Reuse every unchanged embedding exactly: only article 7 is recoded.
        vectors_by_id = {card.card_id: vector for card, vector in zip(current_cards, current_vectors, strict=True)}
        replacement = next(card for card in updated_cards if card.article_id == ARTICLE)
        replacement_vector = normalize(encoder.encode([replacement.text], prefix=""))[0]
        updated_vectors = np.stack([replacement_vector if card.article_id == ARTICLE
                                    else vectors_by_id[card.card_id] for card in updated_cards])
        document_ms = (time.perf_counter() - started) * 1000
        over_limit = encoder.truncated_count([card.text for card in updated_cards if card.article_id == ARTICLE])
        bm25_current = Bm25Index(card_chunks(current_cards, rows[0]["edition_id"]))
        bm25_updated = Bm25Index(card_chunks(updated_cards, rows[0]["edition_id"]))
        keys = [f"{row['case_id']}:{variant}" for row in rows for variant in ("blind", "raw")]
        queries = [state["rows"][key]["query"] for key in keys]
        started = time.perf_counter()
        query_vectors = normalize(encoder.encode(queries, prefix=DENSE_QUERY_PREFIX))
        query_ms = (time.perf_counter() - started) * 1000
        outcomes = {}
        for key, query, vector in zip(keys, queries, query_vectors, strict=True):
            structural_bm25 = state["rows"][key]["rankings"]["structural.bm25"]
            pair = {}
            for label, card_list, vectors, lexical in (
                ("baseline", current_cards, current_vectors, bm25_current),
                ("verbatim", updated_cards, updated_vectors, bm25_updated),
            ):
                dense = rank_cards(card_list, vectors @ vector)
                bm25 = rank_cards(card_list, lexical._bm25.get_scores(tokenize(query)))
                pair[label] = method_rankings(dense, bm25, structural_bm25)
            if pair["baseline"] != previous["rows"][key]["new"]:
                raise ValueError(f"recomputed current baseline differs from saved article-42 trace: {key}")
            outcomes[key] = pair
        trace = {
            "fingerprint": experiment_fingerprint, "document_encode_ms": document_ms,
            "query_encode_ms": query_ms, "article7_over_512_tokens": over_limit,
            "rows": outcomes,
        }
        atomic_json(args.out, trace)

    summary = {
        "edition_id": rows[0]["edition_id"],
        "corpus_sha256": state["fingerprint"]["corpus_sha256"],
        "dense_model": DENSE_MODEL,
        "article7_chars": len(article7.text),
        "article7_summary_chars": len(next(card.text for card in current_cards if card.article_id == ARTICLE)),
        "article7_over_512_tokens": trace["article7_over_512_tokens"],
        "baseline_cards_sha256": experiment_fingerprint["baseline_cards"],
        "verbatim_cards_sha256": experiment_fingerprint["verbatim_cards"],
        "document_encode_ms": trace["document_encode_ms"],
        "query_encode_ms": trace["query_encode_ms"],
        "variants": {variant: metrics_summary(rows, trace["rows"], variant) for variant in ("blind", "raw")},
    }
    args.report.write_text(markdown_report(summary), encoding="utf-8")
    for variant, data in summary["variants"].items():
        rrf = data["methods"]["rrf_summary_dense_bm25"]
        print(f"{variant}: RRF Hit@3 {rrf['3']['baseline']['hit_count']}→{rrf['3']['verbatim']['hit_count']}, "
              f"Hit@5 {rrf['5']['baseline']['hit_count']}→{rrf['5']['verbatim']['hit_count']}, "
              f"Hit@10 {rrf['10']['baseline']['hit_count']}→{rrf['10']['verbatim']['hit_count']}")


if __name__ == "__main__":
    main()
