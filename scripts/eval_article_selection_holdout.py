#!/usr/bin/env python3
"""One-shot holdout evaluation of the article selection frozen on dev."""

from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import rank_cards  # noqa: E402
from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_QUERY_PREFIX  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.article_selection_common import (article_bm25, corrected_dense_cards,  # noqa: E402
                                              metric)
from scripts.eval_article_dense_reserve_dev import top5_then_dense_tail  # noqa: E402
from scripts.report_article_selection_dev import dev_metrics  # noqa: E402
from scripts.run_frozen_article_rrf import (LOCAL_DENSE_MODEL, QUERY_MAX_TOKENS,  # noqa: E402
                                            QUERY_WINDOW_OVERLAP, build_representations,
                                            dense_query_windows, load_queries,
                                            query_token_count)
from scripts.validate_article_top5_selection_dev import bm25_restricted_selection  # noqa: E402

QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
SCENARIOS = ROOT / "data/analysis/simple_scenario_combined.jsonl"
SUMMARIES = ROOT / "data/analysis/article_summaries_deepseek.jsonl"
FROZEN_DIR = ROOT / "data/law/2026-08-04-frozen"
CORRECTED_DIR = ROOT / "data/law/2026-08-04"
DETAILS = ROOT / "data/analysis/article_selection_holdout_full_query.json"
REPORT = ROOT / "evals/reports/article_selection_holdout_full_query.md"
CHECKPOINT = ROOT / "data/analysis/article_selection_holdout_full_query.checkpoint.json"
CARD_VECTORS = ROOT / "data/analysis/article_selection_holdout_full_query_cards.npy"
CARD_VECTORS_META = ROOT / "data/analysis/article_selection_holdout_full_query_cards.meta.json"
EXPECTED = {
    "queries": "4c7014674c6659faf75bf72c7d61017803418c40da432b1b672acbcb2bd59c6e",
    "scenarios": "c1fa616fd6cb144ae1a86f64477aa6c8369c3f03e7d80c9d34fb3ffa39c8e50a",
    "summaries": "d0fca983b02b01a1207da3dc0be012462d93e3bed8efa514d1ec099377519749",
    "frozen_units": "c8287339c1139fda5853322658c3909121f3b7dbd14aff99c49146ab71a610df",
    "corrected_units": "a24917d32161cd35bbc3c25a36c3b164e0cd09c732f976454cdb6ac6969ee527",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true",
                        help="Regenerate aggregate report from the saved one-shot trace")
    args = parser.parse_args()
    if args.report_only:
        saved = json.loads(DETAILS.read_text(encoding="utf-8"))
        if saved.get("split") != "holdout" or saved.get("cases") != 50 or saved.get("input_sha256") != EXPECTED:
            raise ValueError("Saved holdout result is incomplete or belongs to different inputs")
        REPORT.write_text(report(saved), encoding="utf-8")
        print(f"wrote {REPORT}")
        return
    if DETAILS.exists() or REPORT.exists():
        raise FileExistsError("holdout evaluation already exists; do not overwrite a one-shot result")
    actual = {"queries": sha(QUERIES), "scenarios": sha(SCENARIOS),
              "summaries": sha(SUMMARIES), "frozen_units": sha(FROZEN_DIR / "norm_units.jsonl"),
              "corrected_units": sha(CORRECTED_DIR / "norm_units.jsonl")}
    if actual != EXPECTED:
        raise ValueError(f"Holdout inputs differ from frozen dev configuration: {actual}")
    if not LOCAL_DENSE_MODEL.is_dir():
        raise FileNotFoundError(f"Local dense model missing: {LOCAL_DENSE_MODEL}")
    rows = load_queries(QUERIES, None, split="holdout")
    if len(rows) != 50 or any(row["blind_truncated"] or row["status"] != "source_verified_span"
                              for row in rows):
        raise ValueError("Holdout queries are incomplete or truncated")
    scenarios = {row["case_id"]: row for row in read(SCENARIOS) if row["split"] == "holdout"}
    if len(scenarios) != 50 or set(scenarios) != {row["case_id"] for row in rows}:
        raise ValueError("Holdout scenario IDs differ")
    if any(set(row["gold_articles"]) != set(scenarios[row["case_id"]]["target"]["gold_articles"])
           for row in rows):
        raise ValueError("Holdout gold labels differ between query and scenario artifacts")

    corrected_units = [NormUnit.model_validate(row) for row in read(CORRECTED_DIR / "norm_units.jsonl")]
    corrected_norm_ids = {unit.norm_id for unit in corrected_units}
    for scenario in scenarios.values():
        norms = scenario["target"]["gold_norms"]
        if {str(norm["article"]) for norm in norms} != set(scenario["target"]["gold_articles"]):
            raise ValueError(f"Gold article/norm labels disagree: {scenario['case_id']}")
        if any(norm.get("norm_id") not in corrected_norm_ids for norm in norms):
            raise ValueError(f"Gold norm absent from corrected corpus: {scenario['case_id']}")
    cards = build_representations(FROZEN_DIR, SUMMARIES)[2]
    transferred = corrected_dense_cards(corrected_units)
    if [(card.card_id, card.text) for card in cards] != [(card.card_id, card.text)
                                                         for card in transferred]:
        raise ValueError("Dense cards changed; frozen dev configuration cannot be reused")
    bm25 = article_bm25(rows, corrected_units)
    encoder = SentenceTransformerEncoder(str(LOCAL_DENSE_MODEL), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    card_text_sha = hashlib.sha256(json.dumps(
        [(card.card_id, card.text) for card in cards], ensure_ascii=False).encode()).hexdigest()
    cache_identity = {"input_sha256": actual, "card_text_sha256": card_text_sha,
                      "model": str(LOCAL_DENSE_MODEL)}
    if CARD_VECTORS.is_file() and CARD_VECTORS_META.is_file():
        if json.loads(CARD_VECTORS_META.read_text(encoding="utf-8")) != cache_identity:
            raise ValueError("Dense card cache belongs to different inputs")
        card_vectors = np.load(CARD_VECTORS, allow_pickle=False)
        if card_vectors.shape[0] != len(cards):
            raise ValueError("Dense card cache shape differs")
    else:
        card_vectors = normalize(encoder.encode([card.text for card in cards], prefix=""))
        np.save(CARD_VECTORS, card_vectors)
        CARD_VECTORS_META.write_text(json.dumps(cache_identity, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    tokenizer = encoder.model.tokenizer
    encoder.model.max_seq_length = QUERY_MAX_TOKENS
    encoder.max_tokens = QUERY_MAX_TOKENS
    rankings = {name: {} for name in ("dense", "full_bm25", "rrf", "baseline", "conservative")}
    if CHECKPOINT.is_file():
        checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        if checkpoint["cache_identity"] != cache_identity:
            raise ValueError("Holdout checkpoint belongs to different inputs")
        cases = checkpoint["cases"]
    else:
        cases = []
    completed = {case["case_id"] for case in cases}
    if len(completed) != len(cases) or not completed <= {row["case_id"] for row in rows}:
        raise ValueError("Holdout checkpoint contains invalid case IDs")
    for case in cases:
        for name, value in case["rankings"].items():
            rankings[name][case["case_id"]] = value
    for row in rows:
        case_id = row["case_id"]
        if case_id in completed:
            continue
        query = row["blind_query"]
        windows = dense_query_windows(query, tokenizer)
        vectors = normalize(encoder.encode(windows, prefix=DENSE_QUERY_PREFIX))
        dense = rank_cards(cards, (card_vectors @ vectors.T).max(axis=1))
        rrf = source_fusion(dense, bm25[case_id])
        baseline = top5_then_dense_tail(rrf, dense)
        conservative = bm25_restricted_selection(baseline, dense, bm25[case_id], cutoff=3, margin=0)
        if any(len(rank) != 84 or len(set(rank)) != 84 for rank in
               (dense, bm25[case_id], rrf, baseline, conservative)):
            raise ValueError(f"Incomplete article ranking: {case_id}")
        if baseline[:3] != conservative[:3] or set(baseline[:10]) != set(conservative[:10]):
            raise ValueError(f"Article selection invariants broken: {case_id}")
        for name, value in (("dense", dense), ("full_bm25", bm25[case_id]), ("rrf", rrf),
                            ("baseline", baseline), ("conservative", conservative)):
            rankings[name][case_id] = value
        cases.append({"case_id": case_id, "case_group_id": row["case_group_id"],
                      "gold_articles": row["gold_articles"],
                      "query_tokens": query_token_count(tokenizer, query),
                      "query_windows": len(windows),
                      "rankings": {name: value[case_id] for name, value in rankings.items()}})
        temporary = CHECKPOINT.with_suffix(".tmp")
        temporary.write_text(json.dumps({"cache_identity": cache_identity, "cases": cases},
                                        ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(CHECKPOINT)
        print(f"scored {len(cases)}/50", flush=True)
    if len(cases) != 50:
        raise ValueError("Holdout checkpoint did not cover all 50 cases")
    metrics = {name: {str(k): metric(rows, value, k) for k in (3, 5, 10)}
               for name, value in rankings.items()}
    gained = []
    lost = []
    changes = []
    for row in rows:
        case_id = row["case_id"]
        before, after = rankings["baseline"][case_id][:5], rankings["conservative"][case_id][:5]
        if set(before) == set(after):
            continue
        added = list(set(after) - set(before))
        removed = list(set(before) - set(after))
        if len(added) != len(removed):
            raise ValueError(f"Unbalanced top-5 change: {case_id}")
        gold = {f"art.{article}" for article in row["gold_articles"]}
        changes.append(case_id)
        gained.extend({"case_id": case_id, "article": article} for article in added if article in gold)
        lost.extend({"case_id": case_id, "article": article} for article in removed if article in gold)
    output = {
        "split": "holdout", "one_shot": True, "cases": len(cases),
        "configuration": {"article_bm25": "full_articles/k1=1.5/b=1/epsilon=0.25/log-threshold=2/strength=0.5",
                          "rrf_k": 30, "rrf_weights": [1, 1], "selection": "RRF top3 -> dense top1 -> RRF to top5 -> dense top5 -> RRF; conservative BM25 rank <=3",
                          "dense_model": str(LOCAL_DENSE_MODEL), "card_max_tokens": 512,
                          "query_max_tokens": QUERY_MAX_TOKENS,
                          "query_window_overlap": QUERY_WINDOW_OVERLAP},
        "input_sha256": actual,
        "dense_card_texts_equal_across_corpora": True,
        "metrics": metrics,
        "top5_changed_case_ids": changes,
        "top5_gold_gains": gained,
        "top5_gold_losses": lost,
        "query_windows": dict(Counter(case["query_windows"] for case in cases)),
        "case_results": cases,
    }
    report_text = report(output)
    DETAILS.parent.mkdir(parents=True, exist_ok=True)
    DETAILS.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report_text, encoding="utf-8")
    print(f"wrote {DETAILS}\nwrote {REPORT}")


def report(data: dict) -> str:
    dev, query_sha, _, _ = dev_metrics()
    if query_sha != data["input_sha256"]["queries"] or \
            sha(CORRECTED_DIR / "norm_units.jsonl") != data["input_sha256"]["corrected_units"]:
        raise ValueError("Dev comparison belongs to different query or corpus inputs")
    labels = {"dense": "Dense", "full_bm25": "BM25, полный текст статьи",
              "rrf": "RRF", "baseline": "RRF + резерв dense",
              "conservative": "Резерв dense + BM25 ≤3"}
    lines = ["# Отбор статей на holdout по полным запросам", "",
             "Однократная проверка конфигурации, выбранной на `dev`: полный довод жалобы + проверенный claim, dense по 226 фиксированным карточкам (`Roflmax/bge-m3-russian-legal`, окно запроса 8192 токенов), BM25 по полным текстам 84 статей исправленного корпуса, RRF `k=30` с равными весами. Базовый порядок: RRF top-3 → dense top-1 → RRF до top-5 → dense top-5 → RRF. Дополнительное осторожное правило допускает статью из исходного top-10 в top-5, если её BM25-ранг ≤3; первые три места и состав top-10 оно сохраняет. Параметры взяты из `dev`, после просмотра `holdout` не менялись.", "",
             "Проверено **50 кейсов, 49 групп закупок**. Все запросы включают полный довод и claim без усечения. Gold не участвовал в ранжировании: он использован для проверки входов и подсчёта метрик. Для holdout использована исходная разметка `simple_scenario_combined.jsonl`; она согласована с gold-статьями в запросах и ID норм исправленного корпуса, но не проходила позднюю ручную переоценку `gold_v2`, выполненную для dev. Старый holdout-отчёт `article_rrf_holdout.md` относится к прежним запросам и другой BM25-ветви; его числа нельзя напрямую считать базой этого сравнения.", "",
             "## Метрики", "",
             "| Метод | Hit@3 | Recall@3 | NDCG@3 | Hit@5 | Recall@5 | NDCG@5 | Все gold@5 | Hit@10 | Recall@10 | NDCG@10 | Все gold@10 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",]
    for name in ("dense", "full_bm25", "rrf", "baseline", "conservative"):
        m = data["metrics"][name]
        lines.append(f"| {labels[name]} | {m['3']['hit']}/50 | {m['3']['recall']:.4f} | {m['3']['ndcg']:.4f} | "
                     f"{m['5']['hit']}/50 | {m['5']['recall']:.4f} | {m['5']['ndcg']:.4f} | {m['5']['all']}/50 | "
                     f"{m['10']['hit']}/50 | {m['10']['recall']:.4f} | {m['10']['ndcg']:.4f} | {m['10']['all']}/50 |")
    lines += ["", "BM25 по полным статьям дал на этой выборке лучший Hit@5 (50/50), "
              "но это наблюдение после открытия holdout, а не основание заменить заранее выбранный метод.", "",
              "## Сравнение выбранных правил с dev", "",
              "| Правило | Dev: Hit@5 | Dev: Recall@5 | Holdout: Hit@5 | Holdout: Recall@5 | Holdout: Hit@10 | Holdout: Recall@10 |",
              "|---|---:|---:|---:|---:|---:|---:|",]
    for name in ("baseline", "conservative"):
        dm, hm = dev[name], data["metrics"][name]
        lines.append(f"| {labels[name]} | {dm['hit']}/137 | {dm['recall']:.4f} | "
                     f"{hm['5']['hit']}/50 | {hm['5']['recall']:.4f} | "
                     f"{hm['10']['hit']}/50 | {hm['10']['recall']:.4f} |")
    lines += ["", "## Эффект осторожного правила", "",
              f"Состав top-5 изменён в {len(data['top5_changed_case_ids'])}/50 кейсах: "
              f"gold-статей добавлено {len(data['top5_gold_gains'])}, "
              f"вытеснено {len(data['top5_gold_losses'])}. Top-3 и состав top-10 сохранены покейсово.", "",
              "## Ограничения интерпретации", "",
              "Этот `holdout` уже использовался для старой проверки article-RRF. Кроме того, в проверке близости текстов найдены 5 компонент с кейсами обоих сплитов: 14 holdout-кейсов связаны с dev-кейсами через близость текста и группы. Поэтому оценка полезна как контроль выбранного правила, но не как полностью независимое подтверждение обобщения. Новые пороги или варианты по этому holdout выбирать нельзя.", "",
              "Смысловые dense-карточки были написаны по замороженному тексту закона. При переносе на исправленный корпус их текст и порядок не изменились, поэтому использованы прежние карточки. Обновление summary-карточек может изменить результат и в этой проверке не оценивалось. Корректность выбора точной части или пункта и юридического вывода эта таблица не измеряет.", "",
              "## Воспроизведение и входы", "",
              "Скрипт откажется перезаписать однократный результат. Покейсовые рейтинги хранятся только в gitignored `data/analysis/article_selection_holdout_full_query.json`, а тексты запросов — в gitignored `data/analysis/article_condition_queries.jsonl`. В репозитории сохраняется агрегированный отчёт.", "",
              "```bash", "./.venv/bin/python scripts/eval_article_selection_holdout.py  # первый полный прогон",
              "./.venv/bin/python scripts/eval_article_selection_holdout.py --report-only  # обновить отчёт без пересчёта holdout",
              "```", "",
              "SHA-256 входов:", ""]
    for key, digest in data["input_sha256"].items():
        lines.append(f"- `{key}`: `{digest}`")
    lines += ["", f"Число окон dense-запроса по кейсам: {dict(sorted((int(k), v) for k, v in data['query_windows'].items()))}.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
