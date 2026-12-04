#!/usr/bin/env python3
"""Compare source-text article BM25 variants on the frozen 139-case dev set."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import ArticleCard, card_chunks, rank_cards, section_cards, source_hash  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.replay_article_rrf import metrics  # noqa: E402
from scripts.run_frozen_article_rrf import (  # noqa: E402
    EXPECTED_CORPUS, load_queries,
)

EDITION = ROOT / "data/law/2026-08-04-frozen/norm_units.jsonl"
QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
BASELINE = ROOT / "data/analysis/frozen_article_rrf_full_arguments_dev.json"
DETAILS = ROOT / "data/analysis/article_verbatim_bm25_dev.json"
REPORT = ROOT / "evals/reports/article_verbatim_bm25_dev.md"
METHODS = ("current", "full_articles", "full_except_42_sections")
CUTOFFS = (3, 5, 10)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_card(unit: NormUnit) -> ArticleCard:
    return ArticleCard(
        article_id=f"art.{unit.article}", norm_id=unit.norm_id,
        card_id=f"art.{unit.article}:full_source", kind="verbatim",
        text=unit.text, source_sha256=source_hash(unit),
    )


def build_variants(units: list[NormUnit]) -> dict[str, list[ArticleCard]]:
    articles = sorted((unit for unit in units if unit.level == "article" and not unit.is_repealed),
                      key=lambda unit: unit.order)
    if len(articles) != 84 or len({unit.article for unit in articles}) != 84:
        raise ValueError("expected 84 unique active articles")
    full = [source_card(unit) for unit in articles]
    article42 = next(unit for unit in articles if unit.article == "42")
    sections = section_cards(article42, units, max_chars=1500)
    if len(sections) != 33 or any(card.article_id != "art.42" for card in sections):
        raise ValueError("article 42 section representation differs from frozen experiment")
    split = [card for card in full if card.article_id != "art.42"] + sections
    if {card.article_id for card in full} != {card.article_id for card in split}:
        raise ValueError("article sets differ")
    if any(card.text != unit.text for card, unit in zip(full, articles, strict=True)):
        raise ValueError("full cards do not contain the exact article text")
    return {"full_articles": full, "full_except_42_sections": split}


def summary(rows: list[dict], rankings: dict[str, dict[str, list[str]]]) -> dict:
    result: dict = {"metrics": {}, "article_hits": {}, "hit_by_42_gold": {}, "pairwise": {}}
    for method in METHODS:
        result["metrics"][method] = {}
        for k in CUTOFFS:
            values = [metrics(row["gold_articles"], rankings[row["case_id"]][method], k)
                      for row in rows]
            result["metrics"][method][str(k)] = {
                "hit": int(sum(x[0] for x in values)),
                "recall": statistics.mean(x[1] for x in values),
                "ndcg": statistics.mean(x[2] for x in values),
                "all": int(sum(x[3] for x in values)),
            }
        result["hit_by_42_gold"][method] = {}
        for label, subset in (("with_42", [row for row in rows if "42" in row["gold_articles"]]),
                              ("without_42", [row for row in rows if "42" not in row["gold_articles"]])):
            result["hit_by_42_gold"][method][label] = {
                "n": len(subset),
                "hit5": sum(metrics(row["gold_articles"], rankings[row["case_id"]][method], 5)[0]
                            for row in subset),
            }
        result["article_hits"][method] = {}
        for article in ("7", "8", "31", "33", "42"):
            gold_rows = [row for row in rows if article in row["gold_articles"]]
            result["article_hits"][method][article] = {
                "gold_n": len(gold_rows),
                "gold_top5": sum(f"art.{article}" in rankings[row["case_id"]][method][:5]
                                 for row in gold_rows),
                "non_gold_top5": sum(f"art.{article}" in rankings[row["case_id"]][method][:5]
                                     for row in rows if article not in row["gold_articles"]),
            }
    for method in METHODS[1:]:
        result["pairwise"][method] = {}
        for k in CUTOFFS:
            gained, lost, same = Counter(), Counter(), 0
            case_gain, case_loss = [], []
            for row in rows:
                gold = {f"art.{value}" for value in row["gold_articles"]}
                before = set(rankings[row["case_id"]]["current"][:k]) & gold
                after = set(rankings[row["case_id"]][method][:k]) & gold
                gained.update(after - before)
                lost.update(before - after)
                old_hit, new_hit = bool(before), bool(after)
                if new_hit and not old_hit:
                    case_gain.append(row["case_id"])
                elif old_hit and not new_hit:
                    case_loss.append(row["case_id"])
                else:
                    same += 1
            result["pairwise"][method][str(k)] = {
                "gold_gained": dict(sorted(gained.items())),
                "gold_lost": dict(sorted(lost.items())),
                "case_hit_gained": case_gain,
                "case_hit_lost": case_loss,
                "case_hit_unchanged": same,
            }
    return result


def report(data: dict) -> str:
    s = data["summary"]
    m = s["metrics"]
    lines = [
        "# BM25 по полным текстам статей: сравнение на dev", "",
        "Сравнение на тех же 139 `dev/blind`-запросах: текущий BM25 (внутренний RRF структурных и смешанных карточек), один полный исходный текст на каждую из 84 статей, а также полные тексты 83 статей вместе с прежними 33 секционными карточками статьи 42. Во всех вариантах BM25 ранжирует статьи напрямую; для 33 карточек статьи 42 берётся максимальный BM25 score. Dense и рабочий pipeline не менялись, `holdout` не использовался.", "",
        f"Корпус: `2026-08-04-frozen`, SHA-256 `{data['corpus_sha256']}`; запросы SHA-256 `{data['queries_sha256']}`; текущий trace SHA-256 `{data['baseline_sha256']}`. Полный текст статьи 42: {data['article42_chars']} символ; самый длинный текст статьи: {data['longest_article_chars']} символ. Все тексты взяты из `NormUnit.text` без ограничения длины.", "",
        "| BM25 | Hit@3 | Recall@3 | NDCG@3 | Hit@5 | Recall@5 | NDCG@5 | All@5 | Hit@10 | Recall@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"current": "Текущий: два набора карточек + RRF",
              "full_articles": "Полные тексты всех статей",
              "full_except_42_sections": "Полные тексты + секции ст. 42"}
    for method in METHODS:
        a, b, c = (m[method][str(k)] for k in CUTOFFS)
        lines.append(f"| {labels[method]} | {a['hit']}/139 | {a['recall']:.3f} | {a['ndcg']:.3f} | "
                     f"{b['hit']}/139 | {b['recall']:.3f} | {b['ndcg']:.3f} | {b['all']}/139 | "
                     f"{c['hit']}/139 | {c['recall']:.3f} |")
    lines += ["", "## Отдельные статьи", "",
              "Числа ниже: попадания в BM25 top-5 при наличии / отсутствии статьи в gold. Отсутствие gold-метки само по себе не доказывает нерелевантность статьи.", "",
              "| Статья | Gold-кейсов | Текущий: gold / вне gold | Полный текст: gold / вне gold | Секции 42: gold / вне gold |",
              "|---|---:|---:|---:|---:|"]
    for article in ("7", "8", "31", "33", "42"):
        cells = [s["article_hits"][method][article] for method in METHODS]
        lines.append(f"| {article} | {cells[0]['gold_n']} | " + " | ".join(
            f"{cell['gold_top5']} / {cell['non_gold_top5']}" for cell in cells) + " |")
    lines += ["", "## Изменения относительно текущего BM25", "",
              "| Вариант | Порог | Добавлено gold-статей | Потеряно gold-статей | Кейсов с новым / потерянным Hit |",
              "|---|---:|---:|---:|---:|"]
    for method in METHODS[1:]:
        for k in CUTOFFS:
            p = s["pairwise"][method][str(k)]
            lines.append(f"| {labels[method]} | @{k} | {sum(p['gold_gained'].values())} | "
                         f"{sum(p['gold_lost'].values())} | "
                         f"{len(p['case_hit_gained'])} / {len(p['case_hit_lost'])} |")
    lines += ["", "## Интерпретация", "",
              f"На этом `dev` BM25 по полным текстам даёт `Hit@5` {m['full_articles']['5']['hit']}/139 против {m['current']['5']['hit']}/139 у текущей ветви. Вариант с секциями статьи 42 даёт {m['full_except_42_sections']['5']['hit']}/139 и находит статью 42 в top-5 только в {s['article_hits']['full_except_42_sections']['42']['gold_top5']}/{s['article_hits']['full_except_42_sections']['42']['gold_n']} её gold-кейсов. Это сильный сигнал против прямого смешивания коротких секций статьи 42 с полными длинными статьями в одном BM25 индексе.", "",
              f"Среди 48 кейсов без gold-статьи 42 `Hit@5` растёт с {s['hit_by_42_gold']['current']['without_42']['hit5']}/48 до {s['hit_by_42_gold']['full_articles']['without_42']['hit5']}/48. Среди 91 кейса с ней `Hit@5` меняется с {s['hit_by_42_gold']['current']['with_42']['hit5']}/91 до {s['hit_by_42_gold']['full_articles']['with_42']['hit5']}/91. Статьи 7 и 8 при полном тексте по-прежнему не попадают в BM25 top-5 ни в одном своём gold-кейсе.", "",
              f"В 91 gold-кейсе статьи 42 медиана числа различных слов запроса составляет {data['article42_query_overlap']['median_query_terms']:.0f}; полный текст статьи 42 содержит медианно {data['article42_query_overlap']['median_full_overlap']:.0f} из них, а лучшая по пересечению секция — {data['article42_query_overlap']['median_best_section_overlap']:.0f}. Это объясняет возможное преимущество полного текста на длинных запросах, но простое пересечение слов не доказывает причину разницы BM25 scores.", "",
              "Варианты с полными статьями отличаются от текущего BM25 не только наличием summary: меняются длины документов, число карточек и статистика IDF. Поэтому результаты показывают эффект замены всей BM25-ветви, а не чистый вклад summary. Сравнение двух новых вариантов изолирует решение оставить статью 42 целой либо разбить её на прежние секции при неизменных текстах остальных 83 статей; при этом из-за разного числа документов меняются средняя длина и IDF BM25.", "",
              f"Средняя длина документа в токенах: полный вариант {data['average_doc_tokens']['full_articles']:.0f}, вариант с секциями 42 — {data['average_doc_tokens']['full_except_42_sections']:.0f}. Это существенно для нормализации длины в BM25.", "",
              f"Подробные покейсовые рейтинги сохранены в локальном `data/analysis/article_verbatim_bm25_dev.json` (SHA-256 `{data['details_sha256']}`). Эта оценка относится к BM25, а не к итоговому dense+BM25 RRF; для финального выбора способа объединения потребуется отдельный прогон с полным dense-рейтингом.", ""]
    return "\n".join(lines)


def main() -> None:
    if sha256(EDITION) != EXPECTED_CORPUS:
        raise ValueError("corpus differs from frozen experiment")
    rows = load_queries(QUERIES, None, split="dev")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    if baseline["split"] != "dev" or baseline["partial"] or len(baseline["cases"]) != 139:
        raise ValueError("expected complete dev baseline")
    if baseline["queries_sha256"] != sha256(QUERIES) or baseline["corpus_sha256"] != sha256(EDITION):
        raise ValueError("baseline input fingerprints differ")
    base_by_id = {case["case_id"]: case for case in baseline["cases"]}
    if set(base_by_id) != {row["case_id"] for row in rows}:
        raise ValueError("baseline IDs differ from queries")
    units = [NormUnit.model_validate_json(line) for line in EDITION.read_text(encoding="utf-8").splitlines() if line]
    variants = build_variants(units)
    indexes = {name: Bm25Index(card_chunks(cards, "2026-08-04"))
               for name, cards in variants.items()}
    rankings = {}
    for row in rows:
        case_id = row["case_id"]
        baseline_case = base_by_id[case_id]
        if sorted(row["gold_articles"]) != sorted(baseline_case["gold_articles"]):
            raise ValueError(f"baseline gold differs: {case_id}")
        tokens = tokenize(row["blind_query"])
        current = baseline_case["rankings"]["blind"]["bm25"]
        rankings[case_id] = {"current": current}
        for name, cards in variants.items():
            rankings[case_id][name] = rank_cards(cards, indexes[name]._bm25.get_scores(tokens))
        if any(len(set(rankings[case_id][name])) != 84 for name in METHODS[1:]):
            raise ValueError(f"incomplete article ranking: {case_id}")
    article42 = next(unit for unit in units if unit.level == "article" and unit.article == "42" and not unit.is_repealed)
    article_lengths = [len(card.text) for card in variants["full_articles"]]
    full42_terms = set(tokenize(article42.text))
    section42_terms = [set(tokenize(card.text)) for card in variants["full_except_42_sections"]
                       if card.article_id == "art.42"]
    gold42_queries = [set(tokenize(row["blind_query"])) for row in rows if "42" in row["gold_articles"]]
    overlap = {
        "median_query_terms": statistics.median(len(query) for query in gold42_queries),
        "median_full_overlap": statistics.median(len(query & full42_terms) for query in gold42_queries),
        "median_best_section_overlap": statistics.median(
            max(len(query & section) for section in section42_terms) for query in gold42_queries),
    }
    data = {
        "split": "dev", "cases": len(rows), "corpus_sha256": sha256(EDITION),
        "queries_sha256": sha256(QUERIES), "baseline_sha256": sha256(BASELINE),
        "article42_chars": len(article42.text), "longest_article_chars": max(article_lengths),
        "card_counts": {name: len(cards) for name, cards in variants.items()},
        "article42_query_overlap": overlap,
        "average_doc_tokens": {name: indexes[name].token_count / len(indexes[name].chunks)
                               for name in variants},
        "summary": summary(rows, rankings),
        "rankings": rankings,
    }
    DETAILS.parent.mkdir(parents=True, exist_ok=True)
    DETAILS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    data["details_sha256"] = sha256(DETAILS)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report(data), encoding="utf-8")
    print(f"wrote {REPORT}\n{report(data).split('## Отдельные статьи')[0]}")


if __name__ == "__main__":
    main()
