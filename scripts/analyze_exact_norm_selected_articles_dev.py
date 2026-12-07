#!/usr/bin/env python3
"""Explain exact-norm misses and isolate the article-set change on dev.

The controlled comparison scores identical full queries against old and new
article sets. Gold is used only after rankings are computed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, load_chunks, tokenize  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts import eval_exact_norm_funnel as norm  # noqa: E402
from scripts import eval_exact_norm_selected_articles_dev as current  # noqa: E402
from scripts.run_frozen_article_rrf import dense_query_windows  # noqa: E402

OLD_ARTICLES = current.ANALYSIS / "article23_cards_dev.json"
OLD_NORMS = current.ANALYSIS / "exact_norm_funnel_dev_gold_v2.jsonl"
DETAILS = current.ANALYSIS / "exact_norm_selected_articles_error_analysis_dev.jsonl"
META = current.ANALYSIS / "exact_norm_selected_articles_error_analysis_dev.meta.json"
REPORT = current.ROOT / "evals/reports/exact_norm_selected_articles_error_analysis_dev.md"


def load_current() -> tuple[list[dict], dict]:
    meta = json.loads(current.META.read_text(encoding="utf-8"))
    expected = {name: norm.sha256(path) for name, path in {
        "queries": current.QUERIES, "gold": current.GOLD,
        "article_fusion": current.FUSION, "article_bm25": current.BM25_ARTICLES,
        "article_reserve": current.RESERVE, "units": current.UNITS,
        "chunks": current.CHUNKS,
    }.items()}
    if meta["input_sha256"] != expected or meta["trace_sha256"] != norm.sha256(current.TRACE):
        raise ValueError("current norm trace has changed inputs")
    rows = [row for row in norm.read_jsonl(current.TRACE)
            if row["cohort"] == "all_specific" and row["method"] == "rrf"]
    if len(rows) != 2 * 164:
        raise ValueError("current norm trace denominator changed")
    return rows, meta


def evaluate() -> tuple[list[dict], dict]:
    current_rows, current_meta = load_current()
    current_by_key = {(row["case_id"], row["gold_norm_id"], row["article_count"]): row
                      for row in current_rows}
    queries = {row["case_id"]: row for row in norm.read_jsonl(current.QUERIES)
               if row["split"] == "dev"}
    cases = sorted(norm.read_jsonl(current.GOLD), key=lambda row: row["case_id"])
    new_articles = current.selected_rankings(cases)
    old_article_trace = json.loads(OLD_ARTICLES.read_text(encoding="utf-8"))
    old_articles = {case["case_id"]:
                    old_article_trace["rankings"][case["case_id"] + ":blind"]
                    [norm.STAGE][norm.ARTICLE_METHOD]
                    for case in cases}
    old_rows = [row for row in norm.read_jsonl(OLD_NORMS)
                if row["cohort"] == "all_specific" and row["article_source"] == "predicted_top10"
                and row["query_variant"] == "argument_claim" and row["method"] == "rrf"]
    old_by_key = {(row["case_id"], row["gold_norm_id"]): row for row in old_rows}
    if (len(old_by_key) != 164 or
            {(case_id, gold) for case_id, gold, _ in current_by_key} != set(old_by_key)):
        raise ValueError("old and new gold labels differ")
    chunks = load_chunks(current.CHUNKS)
    unit_list = [NormUnit.model_validate(row) for row in norm.read_jsonl(current.UNITS)]
    units = {unit.norm_id: unit for unit in unit_list}
    by_article: dict[str, list[int]] = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for article in {article_key(norm_id) for norm_id in chunk.norm_ids}:
            by_article[article].append(i)
    encoder = SentenceTransformerEncoder(str(current.MODEL), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=current.CACHE,
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None or dense.truncated:
        raise ValueError("m700 dense cache unavailable")
    encoder.model.max_seq_length = 8192
    encoder.max_tokens = 8192
    bm25 = Bm25Index(chunks)
    rows = []
    for number, case in enumerate(cases, 1):
        case_id = case["case_id"]
        if not any(row["case_id"] == case_id for row in current_rows):
            continue
        query = queries[case_id]["blind_query"]
        vectors = normalize(encoder.encode(dense_query_windows(query, encoder.model.tokenizer),
                                           prefix=DENSE_QUERY_PREFIX))
        dense_scores = (dense._vectors @ vectors.T).max(axis=1)
        bm25_scores = bm25._bm25.get_scores(tokenize(query))
        gold_units = [unit for unit in norm.resolved_gold_units(case, units)
                      if unit.level != "article"]
        old_set = old_articles[case_id][:10]
        new_set = new_articles[case_id][:10]
        orders = {}
        for name, selected in (("old", old_set), ("new", new_set)):
            candidate = sorted({i for article in selected for i in by_article.get(article, [])})
            d = norm.ranked_indices(dense_scores, candidate)
            b = norm.ranked_indices(bm25_scores, candidate)
            orders[name] = norm.fuse_indices(d, b)
        local_orders = {}
        for gold in gold_units:
            article = article_key(gold.norm_id)
            if article not in local_orders:
                candidates = by_article[article]
                d = norm.ranked_indices(dense_scores, candidates)
                b = norm.ranked_indices(bm25_scores, candidates)
                local_orders[article] = {"bm25": b, "dense": d,
                                         "rrf": norm.fuse_indices(d, b)}
            local = local_orders[article]
            local_rank = {method: next((rank for rank, i in enumerate(order, 1)
                                        if norm.is_match(gold, chunks[i], units)), None)
                          for method, order in local.items()}
            old_rank = old_set.index(article) + 1 if article in old_set else None
            old_diag = norm.diagnose(gold, old_rank,
                                     [chunks[i] for i in by_article[article]],
                                     [chunks[i] for i in orders["old"]], units)
            new_row = current_by_key[case_id, gold.norm_id, 10]
            if new_row["hierarchy_rank"] != next(
                    (rank for rank, i in enumerate(orders["new"], 1)
                     if norm.is_match(gold, chunks[i], units)), None):
                raise ValueError("new ranking does not replay")
            # Verify the packed result separately; the condition above checks ranking only.
            if new_row["budget_hit"] != any(norm.is_match(gold, chunk, units)
                                             for chunk in norm.budget_pack([chunks[i] for i in orders["new"]])):
                raise ValueError("new packed result does not replay")
            old_previous = old_by_key[case_id, gold.norm_id]
            top_new = orders["new"][:20]
            top_new_articles = Counter(article_key(chunks[i].norm_ids[0]) for i in top_new)
            rows.append({"case_id": case_id, "case_group_id": case["case_group_id"],
                         "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                         "gold_article": article, "gold_text_chars": len(gold.text),
                         "gold_has_article_reference": "стать" in gold.text.casefold(),
                         "old_article_rank": old_articles[case_id].index(article) + 1,
                         "new_article_rank": new_articles[case_id].index(article) + 1,
                         "old_full_query_chunk_rank": old_diag["hierarchy_rank"],
                         "old_full_query_budget_hit": old_diag["budget_hit"],
                         "new_full_query_chunk_rank": new_row["hierarchy_rank"],
                         "new_full_query_budget_hit": new_row["budget_hit"],
                         "new_top5_chunk_rank": current_by_key[case_id, gold.norm_id, 5]["hierarchy_rank"],
                         "new_top5_budget_hit": current_by_key[case_id, gold.norm_id, 5]["budget_hit"],
                         "old_clipped_query_budget_hit": old_previous["budget_hit"],
                         "old_clipped_query_loss": old_previous["first_loss"],
                         "new_loss": new_row["first_loss"],
                         "local_rank": local_rank,
                         "new_top20_gold_article_chunks": top_new_articles[article],
                         "new_top20_article_counts": dict(top_new_articles),
                         "new_top20_chunk_ids": [chunks[i].chunk_id for i in top_new]})
        print(f"analyzed {number}/{len(cases)}", flush=True)
    if len(rows) != 164:
        raise ValueError("analysis denominator changed")
    meta = {"input_sha256": {**current_meta["input_sha256"],
                             "current_trace": norm.sha256(current.TRACE),
                             "old_articles": norm.sha256(OLD_ARTICLES),
                             "old_norm_trace": norm.sha256(OLD_NORMS)},
            "query": "full argument + verified claim", "split": "dev",
            "primary_cases": 129, "primary_norms": 164,
            "budget_chunks": 20, "budget_tokens": 3000}
    return rows, meta


def render(rows: list[dict], meta: dict) -> str:
    n = len(rows)
    by_art = defaultdict(list)
    by_norm = defaultdict(list)
    for row in rows:
        by_art[row["gold_article"]].append(row)
        by_norm[row["gold_norm_id"]].append(row)
    old_article = sum(row["old_article_rank"] <= 10 for row in rows)
    new_article = sum(row["new_article_rank"] <= 10 for row in rows)
    old_budget = sum(row["old_full_query_budget_hit"] for row in rows)
    new_budget = sum(row["new_full_query_budget_hit"] for row in rows)
    old_clipped = sum(row["old_clipped_query_budget_hit"] for row in rows)
    article_gain = [row for row in rows if row["old_article_rank"] > 10 and row["new_article_rank"] <= 10]
    article_loss = [row for row in rows if row["old_article_rank"] <= 10 and row["new_article_rank"] > 10]
    controlled_gain = [row for row in rows if not row["old_full_query_budget_hit"] and row["new_full_query_budget_hit"]]
    controlled_loss = [row for row in rows if row["old_full_query_budget_hit"] and not row["new_full_query_budget_hit"]]
    retained_article_losses = [row for row in controlled_loss if row["new_article_rank"] <= 10]
    common_article = [row for row in rows if row["old_article_rank"] <= 10
                      and row["new_article_rank"] <= 10]
    missed = [row for row in rows if row["new_loss"] == "chunk_top20_miss"]
    local_easy = [row for row in missed if row["local_rank"]["rrf"] is not None
                  and row["local_rank"]["rrf"] <= 5]
    local_hard = [row for row in missed if row["local_rank"]["rrf"] is not None
                  and row["local_rank"]["rrf"] > 5]
    old_article_trace = json.loads(OLD_ARTICLES.read_text(encoding="utf-8"))
    new_article_trace = current.selected_rankings(norm.read_jsonl(current.GOLD))
    chunk_counts = Counter(article_key(chunk.norm_ids[0]) for chunk in load_chunks(current.CHUNKS))
    old_pool, new_pool, overlap = [], [], []
    for case_id in sorted({row["case_id"] for row in rows}):
        old_set = old_article_trace["rankings"][case_id + ":blind"][norm.STAGE][norm.ARTICLE_METHOD][:10]
        new_set = new_article_trace[case_id][:10]
        old_pool.append(sum(chunk_counts[article] for article in old_set))
        new_pool.append(sum(chunk_counts[article] for article in new_set))
        overlap.append(len(set(old_set) & set(new_set)))
    p1_id = "44FZ:2026-08-04:art.42:ch.2:p.1"
    p4_id = "44FZ:2026-08-04:art.42:ch.2:p.4"
    p1, p4 = by_norm[p1_id], by_norm[p4_id]
    p1_rows = [row for row in norm.read_jsonl(current.TRACE)
               if row["cohort"] == "all_specific" and row["article_count"] == 10
               and row["gold_norm_id"] == p1_id]
    p1_method_hits = {method: sum(row["budget_hit"] for row in p1_rows if row["method"] == method)
                      for method in current.METHODS}
    art7_miss = [row for row in missed if row["gold_article"] == "art.7"]
    art42_miss = [row for row in missed if row["gold_article"] == "art.42"]
    lines = ["# Почему новые статьи не превращаются в точные нормы · dev", "",
             "Срез: 129 кейсов, 164 gold-нормы части/пункта. Сравнение старого и "
             "выбранного набора top-10 статей сделано на **одном полном запросе** "
             "(довод + проверенный claim), одном m700-корпусе и одном RRF-ранжировании чанков. "
             "Отдельно указан прежний результат с укороченным запросом; он не является "
             "контролируемым сравнением.", "",
             "## Воронка и контролируемая замена статей", "",
             "| Набор статей | Gold-статьи в top-10 | Нормы в бюджете |",
             "|---|---:|---:|",
             f"| Прежний top-10, полный запрос для чанков | {old_article}/{n} | {old_budget}/{n} |",
             f"| Выбранный top-10, тот же запрос для чанков | {new_article}/{n} | {new_budget}/{n} |",
             f"| Прежний top-10 и прежний короткий запрос | — | {old_clipped}/{n} |", "",
             f"Новый набор возвращает статьи для {len(article_gain)} gold-вхождений "
             f"и теряет для {len(article_loss)}; при фиксированном поиске чанков возвращает "
             f"{len(controlled_gain)} норм и теряет {len(controlled_loss)}. "
             f"У {len(retained_article_losses)} из {len(controlled_loss)} потерь gold-статья "
             "осталась в top-10: у "
             f"{sum(row['new_full_query_chunk_rank'] is None or row['new_full_query_chunk_rank'] > 20 for row in retained_article_losses)} "
             "из них нужный чанк ушёл ниже top-20, у остальных не прошёл бюджет. "
             f"Медиана пула выросла с {statistics.median(old_pool):g} до "
             f"{statistics.median(new_pool):g} чанков на кейс; медиана пересечения "
             f"старого и нового top-10 — {statistics.median(overlap):g} статей. "
             "Это эффект состава кандидатов, а не только наличия gold-статьи.", "",
             f"Для {len(common_article)} вхождений, где gold-статья есть в обоих наборах, "
             f"попадание нормы в бюджет снижается с "
             f"{sum(row['old_full_query_budget_hit'] for row in common_article)}/{len(common_article)} "
             f"до {sum(row['new_full_query_budget_hit'] for row in common_article)}/{len(common_article)}. "
             "Среди семи новых вхождений gold-статьи норма проходит в бюджет "
             "лишь один раз; среди четырёх потерянных вхождений старая норма проходила тоже "
             "один раз. Основные −11 возникают внутри общего набора gold-статей.", "",
             f"Прежний короткий запрос со старым набором давал {old_clipped}/{n}; "
             f"старый набор с полным запросом даёт {old_budget}/{n}. "
             "Это разные условия, поэтому разницу между ними нельзя приписать "
             "только длине запроса.", "",
             "## Где теряются нормы после выбранного top-10", "",
             "| Gold-статья | Норм | Статья @10 | Норма @20 | Норма в бюджете | Потерь @20 при найденной статье |",
             "|---|---:|---:|---:|---:|---:|"]
    for art, sample in sorted(by_art.items(), key=lambda item: (-len(item[1]), item[0])):
        lines.append(f"| {art} | {len(sample)} | "
                     f"{sum(row['new_article_rank'] <= 10 for row in sample)} | "
                     f"{sum(row['new_full_query_chunk_rank'] is not None and row['new_full_query_chunk_rank'] <= 20 for row in sample)} | "
                     f"{sum(row['new_full_query_budget_hit'] for row in sample)} | "
                     f"{sum(row['new_loss'] == 'chunk_top20_miss' for row in sample)} |")
    lines += ["", f"Среди {len(missed)} потерь на общем ранжировании "
              f"{len(local_easy)} имеют локальный RRF-ранг нормы ≤5 внутри gold-статьи, "
              f"{len(local_hard)} — ранг >5. Первый тип указывает на конкуренцию "
              "между статьями, второй — на слабый сигнал точной нормы даже внутри статьи. "
              "Это диагностическое разделение по порогу, не причинный эксперимент.", "",
              "## Частые gold-нормы", "",
              "| Gold-норма | Вхождений | Статья @10 | Локальный RRF @5 | Общий @20 | В бюджете |",
              "|---|---:|---:|---:|---:|---:|"]
    for norm_id, sample in sorted(by_norm.items(), key=lambda item: (-len(item[1]), item[0]))[:12]:
        lines.append(f"| `{norm_id.split('2026-08-04:')[-1]}` | {len(sample)} | "
                     f"{sum(row['new_article_rank'] <= 10 for row in sample)} | "
                     f"{sum(row['local_rank']['rrf'] is not None and row['local_rank']['rrf'] <= 5 for row in sample)} | "
                     f"{sum(row['new_full_query_chunk_rank'] is not None and row['new_full_query_chunk_rank'] <= 20 for row in sample)} | "
                     f"{sum(row['new_full_query_budget_hit'] for row in sample)} |")
    lines += ["", "## Проверенные механизмы", "",
              f"**Короткая отсылка ст. 42 ч. 2 п. 1.** В статье она найдена "
              f"{sum(row['new_article_rank'] <= 10 for row in p1)}/{len(p1)} раз, "
              f"но локальный RRF ставит её в top-5 лишь {sum(row['local_rank']['rrf'] <= 5 for row in p1)}/{len(p1)}. "
              f"В общем бюджете BM25 находит её {p1_method_hits['bm25']}/{len(p1)}, "
              f"dense — {p1_method_hits['dense']}/{len(p1)}, "
              f"RRF — {p1_method_hits['rrf']}/{len(p1)}. "
              "BM25-сигнал здесь мешает dense; правило следует проверять на классе коротких "
              "отсылок, а не подгонять под один ID.", "",
              f"**Ст. 42 ч. 2 п. 4.** При статье в top-10 во всех {len(p4)} случаях "
              f"локальный RRF даёт top-5 в {sum(row['local_rank']['rrf'] <= 5 for row in p4)}, "
              f"а общий бюджет — в {sum(row['new_full_query_budget_hit'] for row in p4)}. "
              f"Промахи top-20 относятся к {len({row['case_group_id'] for row in p4 if row['new_loss'] == 'chunk_top20_miss'})} "
              "группам, поэтому повторяющиеся жалобы нельзя считать независимыми.", "",
              f"**Ст. 7 ч. 3.** Для всех {len(art7_miss)} промахов при найденной статье "
              "локальный ранг нормы ≤3, но в общем top-20 нет ни одного чанка "
              "статьи 7. Здесь проблема возникает при объединении статей. "
              f"У статьи 42, напротив, в {sum(row['local_rank']['rrf'] > 5 for row in art42_miss)}/{len(art42_miss)} "
              "промахов норма уже ниже локального top-5.", "",
              "**Бюджет.** Из 164 норм после выбранного top-10 только 4 "
              "достигли общего top-20, но не вошли в 3000 токенов. Это менее "
              "крупный источник потерь, чем ранжирование чанков.", "",
              "## Проверяемые гипотезы", "",
              "1. **Отбор норм внутри статьи до общего объединения.** Сравнить общий RRF "
              "с локальным пулом лучших норм каждой статьи и вторым ранжированием "
              "при том же 20/3000 бюджете. Проверить отдельно ст. 7 и 42, "
              "парные выигрыши и потери. Простые квоты ранее ухудшали результат, "
              "поэтому механический лимит чанков на статью не подходит.", "",
              "2. **Структурный маршрут для коротких отсылок.** Искать по связанным "
              "содержательным нормам (например, ст. 33), затем возвращать точный пункт "
              "обязанности в извещении. Считать точный пункт, ложные добавления и "
              "вытеснение других норм.", "",
              "3. **Учитывать конфликт BM25 и dense для коротких норм.** Проверить "
              "адаптивные веса RRF по наблюдаемым признакам нормы (длина, тип, отсылка) "
              "и запросы по аргументу, claim и фокусному фрагменту. Контроль — весь dev, "
              "локальный ранг, общий бюджет и ложные подъёмы соседних пунктов.", "",
              "4. **Уточнить представления общих норм.** Для ст. 31 ч. 6 проверить "
              "дополнительное поисковое описание лицензий и СРО; для ст. 7 ч. 3 "
              "локальный ранг уже хороший, нужен прежде всего способ сохранить "
              "кандидата при глобальном объединении. Цитату закона не менять.", "",
              "5. **Пересмотреть упаковку контекста после улучшения рангов.** "
              "Сравнить жадную упаковку с добором после top-20 и выбором короткой "
              "точной нормы вместо длинного родителя. Контроль — полнота исходного "
              "текста и число вытесненных норм.", "",
              "Все гипотезы проверять на dev по группам кейсов. Holdout оставить для "
              "однократной оценки выбранного метода. Нынешняя таблица измеряет "
              "совпадение ID и текстовое покрытие, а не юридическую достаточность ответа.", "",
              "## Воспроизведение", "",
              "`.venv/bin/python scripts/analyze_exact_norm_selected_articles_dev.py` "
              "или `--report-only` для пересборки из trace.", "",
              "Детальные строки сохранены в gitignored "
              "`data/analysis/exact_norm_selected_articles_error_analysis_dev.jsonl`.", "",
              "SHA-256 входов:"]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.append(f"- `analysis_trace`: `{meta['trace_sha256']}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    report_only = sys.argv[1:] == ["--report-only"]
    if sys.argv[1:] and not report_only:
        raise SystemExit("usage: analyze_exact_norm_selected_articles_dev.py [--report-only]")
    if report_only:
        meta = json.loads(META.read_text(encoding="utf-8"))
        expected = {**json.loads(current.META.read_text(encoding="utf-8"))["input_sha256"],
                    "current_trace": norm.sha256(current.TRACE),
                    "old_articles": norm.sha256(OLD_ARTICLES),
                    "old_norm_trace": norm.sha256(OLD_NORMS)}
        if meta["input_sha256"] != expected or meta["trace_sha256"] != norm.sha256(DETAILS):
            raise ValueError("analysis trace has changed inputs")
        rows = norm.read_jsonl(DETAILS)
    else:
        rows, meta = evaluate()
        DETAILS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8")
        meta["trace_sha256"] = norm.sha256(DETAILS)
        META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(render(rows, meta), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
