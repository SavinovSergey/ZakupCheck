#!/usr/bin/env python3
"""Factorial dev ablation of the three article-7 search-only facets."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import card_chunks, cards_fingerprint, rank_cards  # noqa: E402
from index.article_condition import article_metrics  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.eval_article7_thematic_cards import FACETS, thematic_article7_cards  # noqa: E402
from scripts.eval_article7_verbatim import ARTICLE, METHODS, method_rankings  # noqa: E402
from scripts.run_article_condition_eval import ANALYSIS, EDITION, atomic_json, eligible_rows, fingerprint, load_cards  # noqa: E402


def subset_names() -> dict[str, tuple[int, ...]]:
    """Fixed 2^3 design, with no facet as the reference."""
    return {"none": ()} | {
        "+".join(f"f{i}" for i in indices): indices
        for size in (1, 2, 3)
        for indices in combinations((1, 2, 3), size)
    }


def subset_cards(base: list, facets: list, indices: tuple[int, ...]) -> list:
    if any(i not in (1, 2, 3) for i in indices) or len(set(indices)) != len(indices):
        raise ValueError("facet indices must be unique and in 1..3")
    return [*base, *(facets[i - 1] for i in indices)]


def summarize(rows: list[dict], outcomes: dict, variant: str) -> dict:
    groups = [row["case_group_id"] for row in rows]
    result: dict = {}
    for subset in subset_names():
        methods = {}
        for method in METHODS:
            per_k = {}
            for k in (3, 5, 10):
                values = [article_metrics(row["gold_articles"], outcomes[f"{row['case_id']}:{variant}"][subset][method], k=k)
                          for row in rows]
                baseline = [article_metrics(row["gold_articles"], outcomes[f"{row['case_id']}:{variant}"]["none"][method], k=k)
                            for row in rows]
                per_k[str(k)] = {
                    "hit_count": int(sum(item["hit"] for item in values)),
                    "recall": statistics.mean(item["recall"] for item in values),
                    "ndcg": statistics.mean(item["ndcg"] for item in values),
                }
                if k == 10 and subset != "none":
                    ci = paired_group_bootstrap(
                        [item["recall"] for item in baseline], [item["recall"] for item in values],
                        groups, samples=5000, seed=20261008,
                    )
                    per_k[str(k)]["recall_delta_ci95"] = [ci.low, ci.high]
            methods[method] = per_k
        article7 = {}
        for k in (3, 5, 10):
            article7[str(k)] = {
                "gold": sum(ARTICLE in outcomes[f"{row['case_id']}:{variant}"][subset]["rrf_summary_dense_bm25"][:k]
                            for row in rows if "7" in row["gold_articles"]),
                "non_gold": sum(ARTICLE in outcomes[f"{row['case_id']}:{variant}"][subset]["rrf_summary_dense_bm25"][:k]
                                for row in rows if "7" not in row["gold_articles"]),
            }
        non_gold_promotions = [row for row in rows if "7" not in row["gold_articles"] and
                               ARTICLE in outcomes[f"{row['case_id']}:{variant}"][subset]["rrf_summary_dense_bm25"][:10]]
        article7["10"]["non_gold_groups"] = len({row["case_group_id"] for row in non_gold_promotions})
        article7["10"]["non_gold_gold_42"] = sum("42" in row["gold_articles"] for row in non_gold_promotions)
        transitions = {method: {"gold_added": [], "gold_lost": [], "art7_new_without_gold": [],
                                "other_gold_lost_when_art7_new": []} for method in METHODS}
        for row in rows:
            key = f"{row['case_id']}:{variant}"
            gold = {f"art.{article}" for article in row["gold_articles"]}
            for method in METHODS:
                old = outcomes[key]["none"][method][:10]
                new = outcomes[key][subset][method][:10]
                added = sorted(gold.intersection(new) - gold.intersection(old))
                lost = sorted(gold.intersection(old) - gold.intersection(new))
                target = transitions[method]
                if added:
                    target["gold_added"].append({"case_id": row["case_id"], "articles": added})
                if lost:
                    target["gold_lost"].append({"case_id": row["case_id"], "articles": lost})
                if ARTICLE not in gold and ARTICLE not in old and ARTICLE in new:
                    target["art7_new_without_gold"].append(row["case_id"])
                    if lost:
                        target["other_gold_lost_when_art7_new"].append({"case_id": row["case_id"], "articles": lost})
        result[subset] = {"methods": methods, "article7": article7, "transitions": transitions}
    return result


def markdown_report(summary: dict) -> str:
    lines = [
        "# Вклад отдельных поисковых карточек статьи 7 (dev)", "",
        "Полный факторный эксперимент `2³`: текущий baseline, каждая карточка отдельно, все три пары и полный набор. Запросы, остальные карточки и формула RRF неизменны. Gold-статья 7 есть в 12 из 139 кейсов. Holdout не использовался.", "",
        f"Редакция `{summary['edition_id']}`; корпус `{summary['corpus_sha256']}`; dense `{summary['dense_model']}`. SHA-256 карточек baseline `{summary['baseline_cards_sha256']}`; полный набор `{summary['all_cards_sha256']}`. Кодирование карточек {summary['card_encode_ms']:.0f} мс, запросов {summary['query_encode_ms']:.0f} мс (это не latency поиска).", "",
        "Обозначения карточек:", "",
        "- `f1` — противоречащие сведения о месте, сроке, результате работ или приёмке;",
        "- `f2` — несовместимые требования в разных положениях документов;",
        "- `f3` — отсутствие существенных сведений об объекте или условиях.", "",
        "`Без gold ст. 7` — потенциально лишний подъём, **не** доказанная юридическая ошибка. Строгий вред — когда после подъёма ст. 7 из top-10 исчезла другая gold-статья; это показано отдельно. Столбцы «+gold/−gold» считают новые/потерянные gold-вхождения относительно baseline и могут включать изменения рангов других статей из-за BM25 IDF и RRF.", "",
    ]
    for variant in ("blind", "raw"):
        data = summary["variants"][variant]
        lines += [f"## {variant} · итоговый RRF", "",
                  "| Карточки | Hit@10 | Recall@10 | NDCG@10 | Gold ст. 7 @10 | Без gold ст. 7 @10 (групп) | +gold/−gold | Потеря gold при новом подъёме ст. 7 | 95% CI ΔRecall@10 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, item in data.items():
            method = item["methods"]["rrf_summary_dense_bm25"]["10"]
            trans = item["transitions"]["rrf_summary_dense_bm25"]
            ci = method.get("recall_delta_ci95")
            ci_text = "—" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            lines.append(f"| `{name}` | {method['hit_count']}/139 | {method['recall']:.3f} | {method['ndcg']:.3f} | "
                         f"{item['article7']['10']['gold']}/12 | {item['article7']['10']['non_gold']}/127 ({item['article7']['10']['non_gold_groups']}) | "
                         f"+{len(trans['gold_added'])}/−{len(trans['gold_lost'])} | "
                         f"{len(trans['other_gold_lost_when_art7_new'])} | {ci_text} |")
        lines += ["", "### Пороговые эффекты итогового RRF", "",
                  "| Карточки | Hit@3 | Hit@5 | Gold ст. 7 @3/@5 | Без gold ст. 7 @3/@5 |",
                  "|---|---:|---:|---:|---:|"]
        for name, item in data.items():
            m = item["methods"]["rrf_summary_dense_bm25"]
            a = item["article7"]
            lines.append(f"| `{name}` | {m['3']['hit_count']}/139 | {m['5']['hit_count']}/139 | "
                         f"{a['3']['gold']}/{a['5']['gold']} | {a['3']['non_gold']}/{a['5']['non_gold']} |")
        lines.append("")
    blind = summary["variants"]["blind"]
    lines += ["## Источники по отдельности · blind/top-10", "",
              "| Карточки | Dense Hit/Recall | Dense gold/без gold ст. 7 | Dense +gold/−gold | BM25 Hit/Recall | BM25 gold/без gold ст. 7 | BM25 +gold/−gold |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, item in blind.items():
        pieces = [f"`{name}`"]
        for method in ("summary.dense", "bm25"):
            m = item["methods"][method]["10"]
            t = item["transitions"][method]
            # Unlike the RRF article-7 column above, these counts are method-specific.
            gold7 = sum("art.7" in summary["rankings"][f"{row['case_id']}:blind"][name][method][:10]
                        for row in summary["rows"] if "7" in row["gold_articles"])
            non_gold7 = sum("art.7" in summary["rankings"][f"{row['case_id']}:blind"][name][method][:10]
                            for row in summary["rows"] if "7" not in row["gold_articles"])
            pieces.extend([f"{m['hit_count']}/139 · {m['recall']:.3f}", f"{gold7}/12 · {non_gold7}/127",
                           f"+{len(t['gold_added'])}/−{len(t['gold_lost'])}"])
        lines.append("| " + " | ".join(pieces) + " |")
    lines += ["", "## Покейсовые переходы · blind/RRF", ""]
    for name in ("f1", "f2", "f3", "f1+f2+f3"):
        t = blind[name]["transitions"]["rrf_summary_dense_bm25"]
        fmt = lambda values: ", ".join(f"{x['case_id']} ({'/'.join(x['articles'])})" for x in values) or "нет"
        lines += [f"- `{name}`: новые gold — {fmt(t['gold_added'])}; потерянные gold — {fmt(t['gold_lost'])}. "]
    lines += ["", "## Ручной аудит потенциально лишних подъёмов · blind", "",
              "- `f1`: 16 кейсов без gold ст. 7, но только 11 разных `case_group_id`; в 11 из 16 gold включает ст. 42. Шесть почти одинаковых доводов об оценке перечня нормативных актов относятся к одной группе и поднимают ст. 7 на 10-е место. Есть также более правдоподобные для ст. 7 случаи несовместимых характеристик и неполного обозначения оборудования, но подтверждённая ФАС метка здесь ст. 33. Одиночная `f1` теряет одну gold-ст. 8 в top-10, хотя в этом кейсе сама ст. 7 не вошла в top-10: это побочный сдвиг рангов, а не прямое вытеснение ст. 8 статьёй 7.",
              "- `f2`: 26 кейсов без gold ст. 7 (21 группа); в 21 из 26 gold включает ст. 42. По кратким формулировкам это в основном ограничения конкуренции конкретной моделью или совокупностью технических характеристик. Слова карточки «требования к товару/участнику/критериям оценки» слишком общие: она поднимает ст. 7 даже без внутреннего противоречия документов. При этом ни один новый gold-кейс ст. 7 не найден.",
              "- `f3`: 14 кейсов без gold ст. 7 (9 групп), в 13 gold включает ст. 42. Типичные доводы — недопуск эквивалента и чрезмерно узкие характеристики, а не отсутствие сведений. Новых попаданий gold-ст. 7 нет; одна другая gold-статья появляется и одна теряется.",
              "Эта ручная оценка выполнена по локальным кратким формулировкам доводов и gold-меткам, а не по полному повторному юридическому разбору решений. Поэтому «без gold» остаётся суррогатом ложного подъёма; подтверждённых юридически ложных срабатываний этим экспериментом не установлено.", "",
              "## Интерпретация и ограничения", "",
              "`f1` — единственная карточка, которая самостоятельно возвращает четыре дополнительных gold-случая ст. 7. `f2` добавляет к `f1` одно вхождение gold-ст. 42 и убирает одиночную потерю ст. 8, но увеличивает число подъёмов ст. 7 вне gold с 16 до 28. `f3` не добавляет выигрыша полному набору на blind, а на raw даёт ещё один подъём вне gold. Поэтому для следующей проверки наиболее экономна `f1`; `f2` может быть полезна только с ограничителем на доказанное противоречие в документах, `f3` сейчас не поддержана метрикой статьи 7.", "",
              "Одиночные и парные варианты сопоставлены с одним baseline; полный набор не равен сумме отдельных эффектов, поскольку ранжирование, max-score свёртка и RRF нелинейны. Эти сравнения exploratory на dev: восемь вариантов повышают риск случайной удачи, поэтому 95% интервалы не корректируют множественное тестирование. Все три карточки остаются только поисковыми подсказками, а не текстом нормы.", "",
              "Воспроизведение: `.venv/bin/python scripts/analyze_article7_facets.py`. Покейсовый trace и запросы остаются локально в gitignored `data/analysis/`; `--report-only` пересобирает отчёт без модели.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--baseline-state", type=Path, default=ANALYSIS / "article_condition_v6_dev_state.json")
    parser.add_argument("--article42-trace", type=Path, default=ANALYSIS / "article42_sections_dev.json")
    parser.add_argument("--thematic-trace", type=Path, default=ANALYSIS / "article7_thematic_cards_dev.json")
    parser.add_argument("--summaries", type=Path, default=ANALYSIS / "article_summaries_deepseek.jsonl")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "article7_facets_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/article7_facets_dev.md")
    args = parser.parse_args()

    rows = eligible_rows(args.queries, "dev")
    cards = load_cards(args.edition_dir, args.summaries)
    state = json.loads(args.baseline_state.read_text(encoding="utf-8"))
    if state["split"] != "dev" or state["fingerprint"] != fingerprint(rows, cards, args.edition_dir):
        raise ValueError("stale or non-dev baseline state")
    article42 = json.loads(args.article42_trace.read_text(encoding="utf-8"))
    if article42["fingerprint"]["base"] != state["fingerprint"]:
        raise ValueError("article-42 trace mismatch")
    all_three = json.loads(args.thematic_trace.read_text(encoding="utf-8"))
    units = [NormUnit.model_validate_json(line) for line in (args.edition_dir / "norm_units.jsonl").read_text(encoding="utf-8").splitlines() if line]
    article7 = next(unit for unit in units if unit.level == "article" and unit.article == "7" and not unit.is_repealed)
    baseline_cards = replacement_cards(cards["summary"], units)
    if cards_fingerprint(baseline_cards) != article42["fingerprint"]["modified_cards"]:
        raise ValueError("article-42 cards changed")
    full_cards = thematic_article7_cards(baseline_cards, article7)
    if (all_three["fingerprint"]["baseline_cards"] != cards_fingerprint(baseline_cards)
            or all_three["fingerprint"]["thematic_cards"] != cards_fingerprint(full_cards)):
        raise ValueError("all-three trace mismatch")
    facets = full_cards[len(baseline_cards):]
    subsets = {name: subset_cards(baseline_cards, facets, indices)
               for name, indices in subset_names().items()}
    fingerprints = {name: cards_fingerprint(card_list) for name, card_list in subsets.items()}
    identity = {"base": state["fingerprint"], "cards": fingerprints,
                "model": DENSE_MODEL, "facets": list(FACETS)}

    if args.report_only:
        trace = json.loads(args.out.read_text(encoding="utf-8"))
        if trace["fingerprint"] != identity:
            raise ValueError("factorial trace fingerprint mismatch")
    else:
        encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        started = time.perf_counter()
        base_vectors = normalize(encoder.encode([card.text for card in baseline_cards], prefix=""))
        facet_vectors = normalize(encoder.encode([card.text for card in facets], prefix=""))
        card_ms = (time.perf_counter() - started) * 1000
        vectors = {name: np.concatenate((base_vectors, facet_vectors[[i - 1 for i in indices]]), axis=0)
                   for name, indices in subset_names().items()}
        bm25 = {name: Bm25Index(card_chunks(card_list, rows[0]["edition_id"]))
                for name, card_list in subsets.items()}
        keys = [f"{row['case_id']}:{variant}" for row in rows for variant in ("blind", "raw")]
        queries = [state["rows"][key]["query"] for key in keys]
        started = time.perf_counter()
        query_vectors = normalize(encoder.encode(queries, prefix=DENSE_QUERY_PREFIX))
        query_ms = (time.perf_counter() - started) * 1000
        outcomes = {}
        for key, query, vector in zip(keys, queries, query_vectors, strict=True):
            structural = state["rows"][key]["rankings"]["structural.bm25"]
            tokenized = tokenize(query)
            current = {}
            for name, card_list in subsets.items():
                dense = rank_cards(card_list, vectors[name] @ vector)
                lexical = rank_cards(card_list, bm25[name]._bm25.get_scores(tokenized))
                current[name] = method_rankings(dense, lexical, structural)
            if current["none"] != article42["rows"][key]["new"]:
                raise ValueError(f"baseline rankings changed: {key}")
            if current["f1+f2+f3"] != all_three["rows"][key]["thematic"]:
                raise ValueError(f"all-three rankings changed: {key}")
            outcomes[key] = current
        trace = {"fingerprint": identity, "card_encode_ms": card_ms,
                 "query_encode_ms": query_ms, "rankings": outcomes}
        atomic_json(args.out, trace)

    summary = {"edition_id": rows[0]["edition_id"],
               "corpus_sha256": state["fingerprint"]["corpus_sha256"],
               "dense_model": DENSE_MODEL,
               "baseline_cards_sha256": fingerprints["none"],
               "all_cards_sha256": fingerprints["f1+f2+f3"],
               "card_encode_ms": trace["card_encode_ms"],
               "query_encode_ms": trace["query_encode_ms"],
               "variants": {variant: summarize(rows, trace["rankings"], variant)
                            for variant in ("blind", "raw")},
               "rows": rows, "rankings": trace["rankings"]}
    args.report.write_text(markdown_report(summary), encoding="utf-8")
    for variant in ("blind", "raw"):
        print(variant)
        for name in subset_names():
            item = summary["variants"][variant][name]
            m = item["methods"]["rrf_summary_dense_bm25"]["10"]
            a = item["article7"]["10"]
            print(f"  {name:8} Hit@10 {m['hit_count']}/139 Recall@10 {m['recall']:.3f} "
                  f"art7 gold/non-gold {a['gold']}/{a['non_gold']}")


if __name__ == "__main__":
    main()
