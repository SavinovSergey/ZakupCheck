#!/usr/bin/env python3
"""Dev-only ablation: three search-only thematic cards for article 7."""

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
from scripts.eval_article7_verbatim import ARTICLE, METHODS, method_rankings  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, EDITION, atomic_json, eligible_rows, fingerprint, load_cards  # noqa: E402

# These are retrieval hypotheses, not quotations or substitutes for NormUnit.text.
# Fixed before scoring the dev set; neither case wording nor gold labels are used.
FACETS = (
    "В извещении и приложенных документах закупки указаны противоречащие друг другу сведения о месте, сроке, результате работ или порядке приемки. Из-за расхождения опубликованная информация об условиях закупки может быть недостоверной.",
    "Разные положения извещения, технического задания или проекта контракта задают несовместимые требования к товару, услуге, участнику или критериям оценки. Участник не может однозначно понять опубликованное условие закупки.",
    "В опубликованных документах закупки отсутствуют существенные сведения об объекте, объеме, характеристиках или условиях исполнения. Неполная информация не позволяет подготовить сопоставимое предложение и определить обязательства.",
)


def thematic_article7_cards(cards: list[ArticleCard], article: NormUnit) -> list[ArticleCard]:
    """Append exactly three article-7 search cards, retaining all existing cards."""
    if article.level != "article" or article.article != "7" or article.is_repealed:
        raise ValueError("active article 7 required")
    existing = [card for card in cards if card.article_id == ARTICLE]
    if len(existing) != 1 or existing[0].norm_id != article.norm_id:
        raise ValueError("expected one matching article-7 summary card")
    if len({card.card_id for card in cards}) != len(cards):
        raise ValueError("duplicate card ids")
    base = existing[0]
    new = [ArticleCard(
        article_id=ARTICLE, norm_id=article.norm_id,
        card_id=f"art.7:retrieval-facet:{i}", kind="retrieval_facet",
        text=f"Статья 7. Принципы открытости и прозрачности. {facet}",
        source_sha256=base.source_sha256,
    ) for i, facet in enumerate(FACETS, 1)]
    return [*cards, *new]


def metrics_summary(rows: list[dict], scored: dict[str, dict], variant: str) -> dict:
    groups = [row["case_group_id"] for row in rows]
    output: dict = {"methods": {}, "article7": {}, "gold_ranks": []}
    for method in METHODS:
        output["methods"][method] = {}
        for k in (3, 5, 10):
            values = {stage: [article_metrics(row["gold_articles"], scored[f"{row['case_id']}:{variant}"][stage][method], k=k)
                              for row in rows] for stage in ("baseline", "thematic")}
            entry = {stage: {metric: statistics.mean(v[metric] for v in values[stage])
                             for metric in ("hit", "recall", "ndcg")}
                     | {"hit_count": int(sum(v["hit"] for v in values[stage]))}
                     for stage in ("baseline", "thematic")}
            for metric in ("hit", "recall", "ndcg"):
                ci = paired_group_bootstrap(
                    [v[metric] for v in values["baseline"]],
                    [v[metric] for v in values["thematic"]], groups,
                    samples=5000, seed=20261008,
                )
                entry[f"{metric}_ci95_delta"] = [ci.low, ci.high]
            output["methods"][method][str(k)] = entry
        added: list[dict] = []
        lost: list[dict] = []
        for row in rows:
            key = f"{row['case_id']}:{variant}"
            gold = {f"art.{article}" for article in row["gold_articles"]}
            old = gold.intersection(scored[key]["baseline"][method][:10])
            new = gold.intersection(scored[key]["thematic"][method][:10])
            if new - old:
                added.append({"case_id": row["case_id"], "articles": sorted(new - old)})
            if old - new:
                lost.append({"case_id": row["case_id"], "articles": sorted(old - new)})
        output["methods"][method]["gold_added_at10"] = added
        output["methods"][method]["gold_lost_at10"] = lost
    for k in (3, 5, 10):
        output["article7"][str(k)] = {}
        for stage in ("baseline", "thematic"):
            gold = [row for row in rows if "7" in row["gold_articles"]]
            non_gold = [row for row in rows if "7" not in row["gold_articles"]]
            ranking = lambda row: scored[f"{row['case_id']}:{variant}"][stage]["rrf_summary_dense_bm25"]
            output["article7"][str(k)][stage] = {
                "gold": sum(ARTICLE in ranking(row)[:k] for row in gold),
                "non_gold": sum(ARTICLE in ranking(row)[:k] for row in non_gold),
            }
    output["gold_n"] = sum("7" in row["gold_articles"] for row in rows)
    output["non_gold_n"] = len(rows) - output["gold_n"]
    for row in rows:
        if "7" not in row["gold_articles"]:
            continue
        key = f"{row['case_id']}:{variant}"
        output["gold_ranks"].append({"case_id": row["case_id"]} | {
            method: [scored[key][stage][method].index(ARTICLE) + 1
                     for stage in ("baseline", "thematic")]
            for method in METHODS
        })
    return output


def markdown_report(summary: dict) -> str:
    lines = [
        "# Статья 7: три тематические поисковые карточки (dev)", "",
        "Контролируемая абляция: к текущим карточкам (включая секционные карточки ст. 42) добавлены три карточки **только ст. 7**. Они описывают противоречивость, неоднозначность и неполноту опубликованных условий. Исходный текст закона, запросы, структурные карточки и формула RRF не менялись. Карточки не являются юридическим доказательством. Holdout не использовался.", "",
        f"Редакция `{summary['edition_id']}`; SHA-256 корпуса `{summary['corpus_sha256']}`; dense `{summary['dense_model']}`. Карточки baseline/thematic `{summary['baseline_cards_sha256']}` / `{summary['thematic_cards_sha256']}`. Новых карточек: 3; усеченных новых карточек при 512 токенах: {summary['facet_truncated_count']}. Время кодирования документов {summary['document_encode_ms']:.0f} мс, запросов {summary['query_encode_ms']:.0f} мс (не latency запроса).", "",
        "Текст добавленных поисковых карточек:", "",
    ]
    lines += [f"{i}. {facet}" for i, facet in enumerate(FACETS, 1)]
    lines.append("")
    for variant, data in summary["variants"].items():
        lines += [f"## {variant} · {summary['n']} кейсов", "",
                  "| Метод | Порог | Hit было → стало | Recall было → стало | NDCG было → стало | 95% CI ΔRecall |",
                  "|---|---:|---:|---:|---:|---:|"]
        for method, metrics in data["methods"].items():
            for k in (3, 5, 10):
                item = metrics[str(k)]
                old, new = item["baseline"], item["thematic"]
                low, high = item["recall_ci95_delta"]
                lines.append(f"| `{method}` | @{k} | {old['hit_count']}/{summary['n']} ({old['hit']:.3f}) → {new['hit_count']}/{summary['n']} ({new['hit']:.3f}) | "
                             f"{old['recall']:.3f} → {new['recall']:.3f} | {old['ndcg']:.3f} → {new['ndcg']:.3f} | [{low:+.3f}, {high:+.3f}] |")
        lines += ["", "### Статья 7 в итоговом RRF", "",
                  f"Gold ст. 7: {data['gold_n']} кейсов; без gold ст. 7: {data['non_gold_n']}. Последняя группа не равна доказанным ложным срабатываниям.", "",
                  "| Порог | При gold ст. 7 | Без gold ст. 7 |", "|---|---:|---:|"]
        for k in (3, 5, 10):
            item = data["article7"][str(k)]
            lines.append(f"| @{k} | {item['baseline']['gold']} → {item['thematic']['gold']} | {item['baseline']['non_gold']} → {item['thematic']['non_gold']} |")
        if variant == "blind":
            lines += ["", "### Что произошло с gold в top-10", ""]
            for method in METHODS:
                changes = data["methods"][method]
                added = changes["gold_added_at10"]
                lost = changes["gold_lost_at10"]
                added_articles = ", ".join(f"{item['case_id']} ({'/'.join(item['articles'])})" for item in added) or "нет"
                lost_articles = ", ".join(f"{item['case_id']} ({'/'.join(item['articles'])})" for item in lost) or "нет"
                lines.append(f"- `{method}`: новых gold-вхождений {len(added)}, потерянных {len(lost)}. Добавлены: {added_articles}. Потеряны: {lost_articles}.")
        if variant == "blind":
            lines += ["", "### Ранги статьи 7 в gold-кейсах", "",
                      "| Кейс | Dense | BM25 | RRF |", "|---|---:|---:|---:|"]
            for row in data["gold_ranks"]:
                lines.append(f"| `{row['case_id']}` | " + " | ".join(
                    f"{row[method][0]} → {row[method][1]}" for method in METHODS) + " |")
        lines.append("")
    blind = summary["variants"]["blind"]
    rrf = blind["methods"]["rrf_summary_dense_bm25"]["10"]
    lines += ["## Вывод по dev/blind", "",
              f"Итоговый RRF улучшил Hit@10 с {rrf['baseline']['hit_count']}/{summary['n']} до {rrf['thematic']['hit_count']}/{summary['n']}, Recall@10 с {rrf['baseline']['recall']:.3f} до {rrf['thematic']['recall']:.3f}. Парный 95% group-bootstrap CI для ΔRecall@10: [{rrf['recall_ci95_delta'][0]:+.3f}, {rrf['recall_ci95_delta'][1]:+.3f}]. Статья 7 попала в top-10 в 5/12 своих gold-кейсов против 1/12; в 28/127 кейсов без её gold-метки она также поднялась в top-10. У RRF новых gold-вхождений 5, потерь нет; одно из новых вхождений — статья 42, поэтому весь выигрыш нельзя приписывать только корректному подъёму статьи 7.", "",
              "У чистого dense Hit@10 снизился со 115/139 до 107/139 и потеряно 10 gold-вхождений, в основном ст. 42. RRF@3 и @5 также не улучшились. Карточки показывают потенциал, но пока не стоит принимать их в основной retriever без контроля числа карточек и ручной проверки 28 подъёмов статьи 7 вне gold.", "",
              "## Ограничения", "",
              "Добавление трёх карточек увеличивает число попыток ст. 7 получить высокий max-score; это нельзя отделить от пользы новых формулировок без отдельного контроля равного числа карточек. Добавление документов также меняет BM25 IDF. Это dev-абляция, а не изменение канонического текста или окончательное решение о конфигурации. Метрики оцениваются по прежним gold-меткам, включая две пары с диагностированной несогласованностью gold ст. 7 и предъявленного условия.", "",
              "Воспроизведение: `.venv/bin/python scripts/eval_article7_thematic_cards.py`. Покейсовый trace локально в `data/analysis/article7_thematic_cards_dev.json`; `--report-only` пересобирает отчёт без модели.", ""]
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
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article7_thematic_cards_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article7_thematic_cards_dev.md")
    args = parser.parse_args()

    rows = eligible_rows(args.queries, "dev")
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.baseline_state.read_text(encoding="utf-8"))
    if state["split"] != "dev" or state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("stale or non-dev baseline state")
    previous = json.loads(args.article42_trace.read_text(encoding="utf-8"))
    if previous["fingerprint"]["base"] != state["fingerprint"]:
        raise ValueError("article-42 trace does not match baseline")
    units = [NormUnit.model_validate_json(line) for line in (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    article7 = next(u for u in units if u.level == "article" and u.article == "7" and not u.is_repealed)
    current_cards = replacement_cards(cards["summary"], units)
    if cards_fingerprint(current_cards) != previous["fingerprint"]["modified_cards"]:
        raise ValueError("article-42 cards changed")
    updated_cards = thematic_article7_cards(current_cards, article7)
    experiment_fingerprint = {
        "previous": previous["fingerprint"], "baseline_cards": cards_fingerprint(current_cards),
        "thematic_cards": cards_fingerprint(updated_cards), "dense_model": DENSE_MODEL,
        "facets": list(FACETS),
    }
    if args.report_only:
        trace = json.loads(args.out.read_text(encoding="utf-8"))
        if trace["fingerprint"] != experiment_fingerprint:
            raise ValueError("local trace fingerprint mismatch")
    else:
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        started = time.perf_counter()
        current_vectors = normalize(encoder.encode([c.text for c in current_cards], prefix=""))
        facet_cards = updated_cards[len(current_cards):]
        facet_vectors = normalize(encoder.encode([c.text for c in facet_cards], prefix=""))
        updated_vectors = np.concatenate((current_vectors, facet_vectors), axis=0)
        document_ms = (time.perf_counter() - started) * 1000
        truncation = encoder.truncated_count([c.text for c in facet_cards])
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
                ("thematic", updated_cards, updated_vectors, bm25_updated),
            ):
                dense = rank_cards(card_list, vectors @ vector)
                bm25 = rank_cards(card_list, lexical._bm25.get_scores(tokenize(query)))
                pair[label] = method_rankings(dense, bm25, structural_bm25)
            if pair["baseline"] != previous["rows"][key]["new"]:
                raise ValueError(f"recomputed baseline differs: {key}")
            outcomes[key] = pair
        trace = {"fingerprint": experiment_fingerprint, "document_encode_ms": document_ms,
                 "query_encode_ms": query_ms, "facet_truncated_count": truncation, "rows": outcomes}
        atomic_json(args.out, trace)
    summary = {
        "n": len(rows), "edition_id": rows[0]["edition_id"],
        "corpus_sha256": state["fingerprint"]["corpus_sha256"], "dense_model": DENSE_MODEL,
        "baseline_cards_sha256": experiment_fingerprint["baseline_cards"],
        "thematic_cards_sha256": experiment_fingerprint["thematic_cards"],
        "document_encode_ms": trace["document_encode_ms"], "query_encode_ms": trace["query_encode_ms"],
        "facet_truncated_count": trace["facet_truncated_count"],
        "variants": {variant: metrics_summary(rows, trace["rows"], variant) for variant in ("blind", "raw")},
    }
    args.report.write_text(markdown_report(summary), encoding="utf-8")
    for variant, data in summary["variants"].items():
        rrf = data["methods"]["rrf_summary_dense_bm25"]
        print(f"{variant}: RRF Hit@10 {rrf['10']['baseline']['hit_count']}→{rrf['10']['thematic']['hit_count']}; "
              f"Recall@10 {rrf['10']['baseline']['recall']:.3f}→{rrf['10']['thematic']['recall']:.3f}; "
              f"art.7 gold@10 {data['article7']['10']['baseline']['gold']}→{data['article7']['10']['thematic']['gold']}")


if __name__ == "__main__":
    main()
