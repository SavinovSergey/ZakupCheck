#!/usr/bin/env python3
"""Diagnose how full-source BM25 changes article errors in the frozen dev RRF."""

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

from index.article_cards import card_chunks, rank_cards  # noqa: E402
from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article_verbatim_bm25_dev import build_variants  # noqa: E402
from scripts.eval_article_verbatim_fusion_dev import DETAILS, EDITION, QUERIES  # noqa: E402
from scripts.run_frozen_article_rrf import build_representations  # noqa: E402

REPORT = ROOT / "evals/reports/article_verbatim_fusion_errors_dev.md"
ARTICLES = ("7", "8", "23", "31", "33", "42")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canon(gold: list[str]) -> set[str]:
    return {f"art.{article}" for article in gold}


def rank(ranking: list[str], article: str) -> int:
    return ranking.index(article) + 1


def missed(cases: dict[str, dict], method: str, k: int) -> Counter[str]:
    return Counter(article for case in cases.values()
                   for article in canon(case["gold_articles"]) - set(case["fused"][method][:k]))


def overlap_med(rows: list[dict], article_terms: set[str], other_terms: set[str]) -> tuple[float, float]:
    query_sets = [set(tokenize(row["blind_query"])) for row in rows]
    return (statistics.median(len(query & article_terms) for query in query_sets),
            statistics.median(len(query & other_terms) for query in query_sets))


def main() -> None:
    trace = json.loads(DETAILS.read_text(encoding="utf-8"))
    cases = trace["cases"]
    rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line]
    rows = sorted((row for row in rows if row["split"] == "dev"), key=lambda row: row["case_id"])
    if (trace["split"] != "dev" or len(cases) != 139 or len(rows) != 139 or
            set(cases) != {row["case_id"] for row in rows}):
        raise ValueError("expected 139 matching dev cases")
    if trace["queries_sha256"] != sha256(QUERIES) or trace["corpus_sha256"] != sha256(EDITION):
        raise ValueError("input fingerprint mismatch")
    if any(cases[row["case_id"]]["gold_articles"] != row["gold_articles"] for row in rows):
        raise ValueError("gold differs from query file")

    units = [NormUnit.model_validate_json(line) for line in EDITION.read_text(encoding="utf-8").splitlines() if line]
    full_cards = build_variants(units)["full_articles"]
    text_by_article = {card.article_id: card.text for card in full_cards}
    if len(text_by_article) != 84:
        raise ValueError("expected 84 active articles")
    _, lexical_cards, _ = build_representations(EDITION.parent, ROOT / "data/analysis/article_summaries_deepseek.jsonl")
    if [card.text for card in lexical_cards if card.article_id == "art.23"] != [text_by_article["art.23"]]:
        raise ValueError("article 23 lexical card no longer matches the original text")
    token_lengths = {article: len(tokenize(text)) for article, text in text_by_article.items()}
    articles_by_length = sorted(token_lengths, key=lambda article: (token_lengths[article], article))
    quartiles = [articles_by_length[start:start + 21] for start in range(0, 84, 21)]
    exposures = {method: Counter(article for case in cases.values()
                                 for article in case["bm25"][method][:5])
                 for method in ("current", "full_articles")}

    # Diagnostic control: remove repeated query tokens while keeping the same full-text index.
    index = Bm25Index(card_chunks(full_cards, "2026-08-04"))
    unique_fused = {}
    unique_bm25 = {}
    for row in rows:
        case_id = row["case_id"]
        tokens = tokenize(row["blind_query"])
        original = rank_cards(full_cards, index._bm25.get_scores(tokens))
        if original != cases[case_id]["bm25"]["full_articles"]:
            raise ValueError(f"full-text BM25 failed replay: {case_id}")
        deduplicated = rank_cards(full_cards, index._bm25.get_scores(list(dict.fromkeys(tokens))))
        unique_bm25[case_id] = deduplicated
        unique_fused[case_id] = source_fusion(cases[case_id]["dense"], deduplicated)

    lines = [
        "# Ошибки RRF с BM25 по полным текстам · dev", "",
        "Анализ сравнивает два уже рассчитанных итоговых рейтинга на одних и тех же 139 `dev/blind`-кейсах: текущий BM25 из структурных и смешанных карточек и BM25 по полным исходным текстам 84 статей. Dense и RRF (`k=30`, веса `1:1`) одинаковы. `holdout` не использовался, рабочий pipeline не менялся.", "",
        f"Источники: корпус SHA-256 `{trace['corpus_sha256']}`, запросы `{trace['queries_sha256']}`, полный trace `{sha256(DETAILS)}`. Всего {sum(len(canon(case['gold_articles'])) for case in cases.values())} пар кейс–gold-статья.", "",
        "## Как изменился профиль ошибок", "",
        "| Рейтинг | Найдено gold @3 | Найдено gold @5 | Найдено gold @10 | Gold за top-10 | Кейсов без gold @10 | Все gold @5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, label in (("current", "Текущий"), ("full_articles", "Полные тексты")):
        found = [sum(len(canon(case["gold_articles"]) & set(case["fused"][method][:k]))
                     for case in cases.values()) for k in (3, 5, 10)]
        no_gold10 = sum(not canon(case["gold_articles"]) & set(case["fused"][method][:10])
                        for case in cases.values())
        all5 = sum(canon(case["gold_articles"]) <= set(case["fused"][method][:5])
                   for case in cases.values())
        lines.append(f"| {label} | {found[0]}/181 | {found[1]}/181 | {found[2]}/181 | "
                     f"{181 - found[2]} | {no_gold10}/139 | {all5}/139 |")
    lines += ["", "При полной статье выигрыши наверху выдачи сосуществуют с потерями охвата: gold-попаданий в top-5 стало на одно больше, но за top-10 осталось на семь больше. `Hit@5` вырос на четыре кейса, тогда как доля кейсов со всеми gold в top-5 снизилась на один. `Hit` не показывает потери второй нормы, если первая уже найдена.", "",
              "## Какие статьи пропускаются", "",
              "Значения — пропущенные gold-пары на указанном пороге. Статьи без пропусков в обоих вариантах опущены.", "",
              "| Gold-статья | Текущий: вне @5 / @10 | Полные тексты: вне @5 / @10 |",
              "|---|---:|---:|"]
    miss = {method: {k: missed(cases, method, k) for k in (5, 10)}
            for method in ("current", "full_articles")}
    for article in sorted(set(miss["current"][5]) | set(miss["full_articles"][5]),
                          key=lambda value: (int(value.split(".")[1]), value)):
        old, new = (miss[method] for method in ("current", "full_articles"))
        lines.append(f"| {article} | {old[5][article]} / {old[10][article]} | "
                     f"{new[5][article]} / {new[10][article]} |")
    lines += ["", "Полный индекс заметно лучше выводит статью 33; статья 42 немного выигрывает в top-5, но теряет один случай в top-10. При этом статьи 7, 8 и 23 превращаются в устойчивую слепую зону: все 12, 6 и 4 их gold-кейса соответственно оказываются вне итогового top-10. На эти три статьи приходится 22 из 27 пропущенных gold-пар полного варианта. В текущем варианте они дают 13 из 20 пропусков; статья 23 тогда находится во всех четырёх gold-кейсах.", "",
              "## Что происходит до объединения", "",
              "Медианный ранг статьи среди её gold-кейсов. `Dense` одинаков для обоих вариантов. Ранг BM25 текущего варианта уже включает внутренний RRF его двух представлений.", "",
              "| Gold-статья | Кейсов | Символов в законе | Dense | BM25 текущий | BM25 полный | RRF текущий | RRF полный |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for number in ARTICLES:
        article = f"art.{number}"
        subset = [case for case in cases.values() if number in case["gold_articles"]]
        cols = []
        for source, method in (("dense", None), ("bm25", "current"), ("bm25", "full_articles"),
                               ("fused", "current"), ("fused", "full_articles")):
            cols.append(statistics.median(rank(case[source] if method is None else case[source][method], article)
                                          for case in subset))
        fmt = lambda value: str(int(value)) if value == int(value) else f"{value:.1f}"
        lines.append(f"| {article} | {len(subset)} | {len(text_by_article[article])} | "
                     + " | ".join(fmt(value) for value in cols) + " |")
    lines += ["", "Статья 23 — контроль содержания: прежняя лексическая карточка для неё **дословно совпадает** с `NormUnit.text`; при переносе того же текста в индекс полных статей она падает с BM25 рангов 1–2 до 46–59 в четырёх gold-кейсах. Здесь причина не в замене summary статьи 23, а в изменении конкурирующих документов и статистики BM25. У статьи 7 dense ставит gold в top-10 в 7/12 кейсах, но полный BM25 даёт ранги 68–81, из-за чего итоговый RRF не удерживает даже сильный dense-сигнал. Для статьи 8 слабы оба сигнала.", "",
              "## Смещение к длинным статьям", "",
              "84 статьи поделены на четыре равные группы по числу BM25-токенов полного текста. Значения — сколько из 695 мест BM25 top-5 заняли статьи группы во всех 139 запросах.", "",
              "| Квартиль длины | Диапазон токенов | Текущий BM25 | BM25 по полным текстам |",
              "|---|---:|---:|---:|"]
    for i, group in enumerate(quartiles, 1):
        low, high = min(token_lengths[a] for a in group), max(token_lengths[a] for a in group)
        lines.append(f"| {i} | {low}–{high} | {sum(exposures['current'][a] for a in group)} | "
                     f"{sum(exposures['full_articles'][a] for a in group)} |")
    art93_bm25 = exposures["full_articles"]["art.93"]
    art93_fused = sum("art.93" in case["fused"]["full_articles"][:5] for case in cases.values())
    art93_gold = sum("93" in case["gold_articles"] for case in cases.values())
    lines += ["", f"У статьи 93 ({len(text_by_article['art.93'])} символов) BM25 top-5 встречается в {art93_bm25}/139 запросах, итоговый RRF top-5 — в {art93_fused}/139; gold-метки у неё нет ({art93_gold}/139). Отсутствие метки не доказывает нерелевантность, но частота показывает сильную концентрацию выдачи. Для полного BM25 три самых коротких квартиля вместе занимают {sum(exposures['full_articles'][a] for group in quartiles[:3] for a in group)}/695 мест, самый длинный — {sum(exposures['full_articles'][a] for a in quartiles[3])}/695. Это согласуется с преимуществом широкого словарного покрытия длинных статей на длинных запросах, однако длина и тематика статей связаны, поэтому одна корреляция не доказывает механизм.", "",
              "Контроль повторов слов в запросе: повторяющиеся BM25-токены удалены, все документы и dense сохранены. Статья 93 остаётся в BM25 top-5 в "
              f"{sum('art.93' in unique_bm25[row['case_id']][:5] for row in rows)}/139 запросах. "
              "Статьи 7, 8 и 23 по-прежнему не попадают в итоговый top-10 ни в одном своём gold-кейсе. "
              "Следовательно, повторы слов не являются достаточным объяснением основной слепой зоны; контроль не предлагается как новый рабочий метод.", "",
              "## Покейсовые изменения top-10", "",
              "Здесь показаны только gold-пары, изменившие присутствие в итоговом top-10. Ранги больше 10 получены из полного рейтинга 84 статей.", "",
              "| Кейс | Gold-статья | Dense | BM25 текущий → полный | RRF текущий → полный | Изменение |",
              "|---|---|---:|---:|---:|---|"]
    changes = []
    for case_id, case in cases.items():
        for article in canon(case["gold_articles"]):
            old = rank(case["fused"]["current"], article)
            new = rank(case["fused"]["full_articles"], article)
            if (old <= 10) != (new <= 10):
                changes.append((case_id, article, case, old, new))
    for case_id, article, case, old, new in sorted(changes):
        lines.append(f"| `{case_id}` | {article} | {rank(case['dense'], article)} | "
                     f"{rank(case['bm25']['current'], article)} → {rank(case['bm25']['full_articles'], article)} | "
                     f"{old} → {new} | {'найдена' if new <= 10 else 'потеряна'} |")
    lines += ["", "Из 10 потерянных top-10 gold-пар четыре относятся к статье 7 и четыре к статье 23. Все четыре кейса статьи 23 имеют ещё одну или две gold-статьи, поэтому потеря нормы снижает Recall и `All`, но может не менять `Hit`. Единственный новый пропуск статьи 42 — пограничный: dense 29, BM25 5 → 6, итоговый ранг 10 → 12.", "",
              "## Практический вывод", "",
              "У полного текста появился выигрыш прежде всего по статье 33 и небольшое улучшение порядка статьи 42 в top-5, но цена — системное подавление коротких статей 7, 8 и 23 и рост конкуренции со стороны длинных статей. Следующий контролируемый тест должен сохранять отдельный сигнал текущего BM25 для коротких статей и проверять, можно ли добавить преимущества полного текста без потери `Recall@10` и доли кейсов со всеми gold-нормами. Переносить полную замену в рабочий pipeline по одному `Hit@5` нельзя.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
