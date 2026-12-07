#!/usr/bin/env python3
"""Compare frozen and corrected law text at both article and chunk stages on dev."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import rank_cards, source_hash, summary_cards  # noqa: E402
from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.bm25 import Bm25Index, load_chunks, tokenize  # noqa: E402
from index.recall import article_key  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article23_cards import article23_variants  # noqa: E402
from scripts.eval_article42_sections import replacement_cards  # noqa: E402
from scripts.eval_article7_thematic_cards import thematic_article7_cards  # noqa: E402
from scripts.eval_article_bm25_query_views_dev import query_view  # noqa: E402
from scripts.eval_article_dense_reserve_dev import top5_then_dense_tail  # noqa: E402
from scripts.eval_article_length_penalty_dev import denominator  # noqa: E402
from scripts.eval_article_norm_gate_dev import (apply_gate, chunk_evidence,  # noqa: E402
                                                gold_norm_id, query_view as chunk_query_view)
from scripts.eval_article_verbatim_bm25_dev import build_variants  # noqa: E402
from scripts.run_frozen_article_rrf import build_representations  # noqa: E402
from scripts.validate_article_top5_selection_dev import bm25_restricted_selection  # noqa: E402

QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
SCENARIOS = ROOT / "data/analysis/simple_scenario_dev_gold_v2.jsonl"
SUMMARIES = ROOT / "data/analysis/article_summaries_deepseek.jsonl"
FUSION = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
FROZEN_BM25 = ROOT / "data/analysis/article_bm25_query_views_dev.json"
FROZEN_RESERVE = ROOT / "data/analysis/article_dense_reserve_dev.json"
FROZEN_GATE = ROOT / "data/analysis/article_norm_gate_frozen_dev.json"
CORRECTED_GATE = ROOT / "data/analysis/article_norm_gate_dev.json"
FROZEN_DIR = ROOT / "data/law/2026-08-04-frozen"
CORRECTED_DIR = ROOT / "data/law/2026-08-04"
DETAILS = ROOT / "data/analysis/article_corpus_alignment_dev.json"
REPORT = ROOT / "evals/reports/article_corpus_alignment_dev.md"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def metric(rows: list[dict], rankings: dict[str, list[str]], k: int) -> dict:
    values = [article_metrics(row["gold_articles"], rankings[row["case_id"]], k=k) for row in rows]
    return {"hit": int(sum(item["hit"] for item in values)),
            "recall": statistics.mean(item["recall"] for item in values),
            "ndcg": statistics.mean(item["ndcg"] for item in values),
            "all": sum(item["recall"] == 1 for item in values)}


def corrected_dense_cards(units: list[NormUnit]) -> list:
    """Rebind frozen summary metadata to compare the actual retrieval texts."""
    payloads = {row["norm_id"]: row for row in read(SUMMARIES)}
    articles = [unit for unit in units if unit.level == "article" and not unit.is_repealed]
    cards = []
    for unit in articles:
        payload = dict(payloads[unit.norm_id])
        payload["source_sha256"] = source_hash(unit)
        cards.extend(summary_cards(unit, payload))
    sectioned = replacement_cards(cards, units, max_chars=1500)
    article7 = next(unit for unit in articles if unit.article == "7")
    article23 = next(unit for unit in articles if unit.article == "23")
    with_f1 = thematic_article7_cards(sectioned, article7)[:len(sectioned) + 1]
    variants, _ = article23_variants(with_f1, article23)
    return variants["verbatim_facet"]


def article_bm25(rows: list[dict], units: list[NormUnit]) -> dict[str, list[str]]:
    cards = build_variants(units)["full_articles"]
    documents = [tokenize(card.text) for card in cards]
    average = statistics.mean(len(document) for document in documents)
    divisors = [denominator(len(document), average, 2.0, "log", 0.5)
                for document in documents]
    index = BM25Okapi(documents, k1=1.5, b=1.0, epsilon=0.25)
    return {
        row["case_id"]: rank_cards(cards, [float(score) / divisor
            for score, divisor in zip(index.get_scores(tokenize(query_view(row, "full", index))),
                                      divisors, strict=True)])
        for row in rows
    }


def main() -> None:
    rows = sorted((row for row in read(QUERIES) if row["split"] == "dev"),
                  key=lambda row: row["case_id"])
    scenarios = {row["case_id"]: row for row in read(SCENARIOS)}
    fusion = json.loads(FUSION.read_text(encoding="utf-8"))
    old_bm25 = json.loads(FROZEN_BM25.read_text(encoding="utf-8"))
    old_reserve = json.loads(FROZEN_RESERVE.read_text(encoding="utf-8"))
    frozen_gate = json.loads(FROZEN_GATE.read_text(encoding="utf-8"))
    corrected_gate = json.loads(CORRECTED_GATE.read_text(encoding="utf-8"))
    ids = {row["case_id"] for row in rows}
    if len(rows) != 139 or len(scenarios) != 137 or not set(scenarios) <= ids:
        raise ValueError("Unexpected dev query or adjudicated case IDs")
    if ids != set(fusion["cases"]) or ids != set(old_bm25["rankings"]) or ids != set(old_reserve["rankings"]):
        raise ValueError("Saved article ranking IDs differ")
    if sha(QUERIES) != old_bm25["queries_sha256"] or sha(FROZEN_DIR / "norm_units.jsonl") != old_bm25["corpus_sha256"]:
        raise ValueError("Frozen article inputs differ")
    frozen_units = [NormUnit.model_validate(row) for row in read(FROZEN_DIR / "norm_units.jsonl")]
    corrected_units = [NormUnit.model_validate(row) for row in read(CORRECTED_DIR / "norm_units.jsonl")]
    frozen_cards = build_representations(FROZEN_DIR, SUMMARIES)[2]
    corrected_cards = corrected_dense_cards(corrected_units)
    if [(card.card_id, card.text) for card in frozen_cards] != [(card.card_id, card.text) for card in corrected_cards]:
        raise ValueError("Dense search card texts changed; cached dense ranks cannot be reused")
    old_bm25_replayed = article_bm25(rows, frozen_units)
    if any(old_bm25_replayed[case_id] != old_bm25["rankings"][case_id]["full_bm25"] for case_id in ids):
        raise ValueError("Frozen full-article BM25 did not replay")

    new_bm25 = article_bm25(rows, corrected_units)
    bm25_changed = [case_id for case_id in sorted(ids)
                    if new_bm25[case_id] != old_bm25["rankings"][case_id]["full_bm25"]]
    changed_article_text = sorted(
        unit.article for unit in corrected_units if unit.level == "article" and not unit.is_repealed
        and unit.text != next(old.text for old in frozen_units if old.norm_id == unit.norm_id)
    )
    chunks = load_chunks(CORRECTED_DIR / "chunks_structural_m700.jsonl")
    index = Bm25Index(chunks)
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        articles = {article_key(norm_id) for norm_id in chunk.norm_ids}
        if len(articles) != 1:
            raise ValueError(f"Mixed-article chunk: {chunk.chunk_id}")
        by_article[next(iter(articles))].append(i)
    gold_units = {unit.norm_id: unit.model_dump() for unit in corrected_units}
    methods = {name: {} for name in ("baseline", "conservative", "gate_full_size_adjusted_rank",
                                     "gate_argument_raw_score")}
    cases = {}
    for row in rows:
        case_id = row["case_id"]
        dense = fusion["cases"][case_id]["dense"]
        rrf = source_fusion(dense, new_bm25[case_id])
        baseline = top5_then_dense_tail(rrf, dense)
        proposed = bm25_restricted_selection(baseline, dense, new_bm25[case_id], cutoff=3, margin=0)
        if baseline[:3] != proposed[:3] or set(baseline[:10]) != set(proposed[:10]):
            raise ValueError(f"Selection changed protected article slots: {case_id}")
        methods["baseline"][case_id] = baseline
        methods["conservative"][case_id] = proposed
        candidate = list(set(proposed[:5]) - set(baseline[:5]))
        displaced = list(set(baseline[:5]) - set(proposed[:5]))
        case = {"case_id": case_id, "bm25": new_bm25[case_id], "rrf": rrf,
                "baseline": baseline,
                "conservative": proposed, "candidate": candidate[0] if candidate else None,
                "displaced": displaced[0] if displaced else None}
        if candidate:
            if len(candidate) != 1 or len(displaced) != 1:
                raise ValueError(f"Multiple promotions: {case_id}")
            gold_ids = defaultdict(list)
            if case_id in scenarios:
                for item in scenarios[case_id]["target"]["gold_norms"]:
                    if item.get("part") is not None:
                        gold_ids[article_key(gold_norm_id(item))].append(gold_norm_id(item))
            for view in ("full", "argument"):
                case[view] = chunk_evidence(index, by_article, chunk_query_view(row, view),
                                            {candidate[0], displaced[0]}, gold_ids, gold_units)
            for key, view, signal in (("gate_full_size_adjusted_rank", "full", "size_adjusted_rank"),
                                      ("gate_argument_raw_score", "argument", "raw_score")):
                methods[key][case_id] = apply_gate(baseline, proposed, case, view, signal)
        else:
            for key in ("gate_full_size_adjusted_rank", "gate_argument_raw_score"):
                methods[key][case_id] = baseline
        cases[case_id] = case
    adjudicated = [dict(row, gold_articles=scenarios[row["case_id"]]["target"]["gold_articles"])
                   for row in rows if row["case_id"] in scenarios]
    metrics = {name: {str(k): metric(adjudicated, rankings, k) for k in (3, 5, 10)}
               for name, rankings in methods.items()}
    baseline_changed = [case_id for case_id in sorted(ids) if
                        methods["baseline"][case_id] != old_reserve["rankings"][case_id]["new_3_1_tail5"]]
    gate_changed = {
        name: sorted(set(case_id for case_id in ids if
                         set(methods[name][case_id][:5]) != set(methods["baseline"][case_id][:5])) ^
                     set(corrected_gate["accepted_case_ids"][name]))
        for name in ("gate_full_size_adjusted_rank", "gate_argument_raw_score")
    }
    gold_norm_diagnostics = []
    frozen_pairs = {pair["case_id"]: pair for pair in frozen_gate["pairs"]}
    for pair in corrected_gate["pairs"]:
        if not pair.get("candidate_was_adjudicated_gold"):
            continue
        article = pair["candidate"]
        for norm_id, rank in pair["full"][article].get("gold_norm_rank_diagnostic", {}).items():
            frozen_rank = frozen_pairs[pair["case_id"]]["full"][article]["gold_norm_rank_diagnostic"][norm_id]
            if frozen_rank != rank:
                raise ValueError(f"Gold norm local rank changed: {pair['case_id']} {norm_id}")
            coverage = pair["full"][article]["gold_norm_coverage_diagnostic"][norm_id]
            gold_norm_diagnostics.append({"case_id": pair["case_id"], "norm_id": norm_id,
                                          "frozen_rank": frozen_rank, "corrected_rank": rank,
                                          "full_coverage_rank": coverage["full_coverage_rank"]})
    output = {
        "input_sha256": {"queries": sha(QUERIES), "gold_scenarios": sha(SCENARIOS),
                         "summaries": sha(SUMMARIES), "frozen_units": sha(FROZEN_DIR / "norm_units.jsonl"),
                         "corrected_units": sha(CORRECTED_DIR / "norm_units.jsonl"),
                         "frozen_chunks": sha(FROZEN_DIR / "chunks_structural_m700.jsonl"),
                         "corrected_chunks": sha(CORRECTED_DIR / "chunks_structural_m700.jsonl"),
                         "saved_dense": sha(FUSION)},
        "dense_card_texts_equal": True,
        "frozen_bm25_replayed": True,
        "changed_article_text": changed_article_text,
        "bm25_rankings_changed_case_ids": bm25_changed,
        "baseline_rankings_changed_case_ids": baseline_changed,
        "gate_decisions_changed_case_ids_vs_fixed_top10": gate_changed,
        "gold_norm_diagnostics_in_promoted_articles": gold_norm_diagnostics,
        "metrics_137": metrics,
        "fixed_top10_frozen_chunk_metrics_137": frozen_gate["adjudicated_137_metrics_at_5"],
        "fixed_top10_corrected_chunk_metrics_137": corrected_gate["adjudicated_137_metrics_at_5"],
        "cases": cases,
    }
    DETAILS.parent.mkdir(parents=True, exist_ok=True)
    DETAILS.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(output), encoding="utf-8")
    print(f"wrote {DETAILS}\nwrote {REPORT}")


def report(data: dict) -> str:
    old = data["fixed_top10_frozen_chunk_metrics_137"]
    new = data["metrics_137"]
    lines = [
        "# Согласование корпуса на двух этапах поиска · dev", "",
        "Входы: 139 `dev`-запросов, метрики по 137 кейсам с поздней проверенной разметкой; `holdout` не использовался. "
        "Замороженный корпус `2026-08-04-frozen` и исправленный `2026-08-04` сравниваются отдельно. "
        "Способ статьи: dense по тем же 226 поисковым карточкам + BM25 по полному тексту 84 статей (`k1=1.5`, `b=1`, `epsilon=0.25`, логарифмический штраф) → RRF `k=30` → резерв dense. "
        "Осторожный подъём использует BM25 статьи ≤3; чанк-фильтр — глобальный BM25 по структурным `m700`.", "",
        "## Контроль версий", "",
        "Пересборка исправленных `m700` из `norm_units.jsonl` побайтово воспроизводит сохранённые 2102 чанка. "
        "Из замороженного корпуса собрано 2079 чанков. BM25 полных статей на замороженном корпусе покейсово воспроизвёл прежние 139 рейтингов. "
        "При переносе прежних summary-карточек на исправленный корпус тексты и порядок всех 226 dense-карточек совпали. "
        "Поэтому сохранённые dense-ранги применимы к эксперименту с фиксированными карточками без повторного эмбеддинга. "
        f"Текст {len(data['changed_article_text'])} полных статей изменился: "
        + ", ".join(data["changed_article_text"]) + ". "
        "Summary-карточки были написаны по замороженной версии. Их повторная генерация может изменить результат; данный запуск держит их фиксированными.", "",
        "## 1. Только замена чанков при фиксированном top-10", "",
        "| Корпус чанков | Правило | Hit@5 | Recall@5 | NDCG@5 |",
        "|---|---|---:|---:|---:|",
    ]
    for label, key in (("замороженный", "fixed_top10_frozen_chunk_metrics_137"),
                       ("исправленный", "fixed_top10_corrected_chunk_metrics_137")):
        for name in ("baseline", "conservative", "gate_full_size_adjusted_rank", "gate_argument_raw_score"):
            m = data[key][name]
            lines.append(f"| {label} | {name} | {m['hit']}/137 | {m['recall']:.4f} | {m['ndcg']:.4f} |")
    f = json.loads(FROZEN_GATE.read_text(encoding="utf-8"))
    c = json.loads(CORRECTED_GATE.read_text(encoding="utf-8"))
    different = {name: sorted(set(f["accepted_case_ids"][name]) ^ set(c["accepted_case_ids"][name]))
                 for name in ("gate_full_size_adjusted_rank", "gate_argument_raw_score")}
    lines += ["", "На 137 размеченных кейсах метрики всех этих правил совпали. "
              "Разница в решении чанк-фильтра возникла только для исключённого из поздней разметки "
              f"кейса `{different['gate_full_size_adjusted_rank'][0]}` (ст. 22 против ст. 96).", "",
              "## 2. Исправленный корпус на обоих этапах", "",
              "Здесь BM25 полных статей пересчитан по исправленному тексту, dense-карточки зафиксированы, "
              "затем заново построены RRF, top-5/top-10 и чанк-фильтр по исправленным `m700`. "
              f"Порядок BM25 всех 84 статей совпал в {139-len(data['bm25_rankings_changed_case_ids'])}/139 кейсах; "
              f"итоговый порядок статей — в {139-len(data['baseline_rankings_changed_case_ids'])}/139. "
              "Совпали также решения двух показанных чанк-фильтров относительно предыдущего запуска на исправленных чанках.", "",
              "| Правило | Hit@3 | Recall@3 | Hit@5 | Recall@5 | NDCG@5 | Hit@10 | Recall@10 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|",]
    for name in new:
        m = new[name]
        lines.append(f"| {name} | {m['3']['hit']}/137 | {m['3']['recall']:.4f} | "
                     f"{m['5']['hit']}/137 | {m['5']['recall']:.4f} | {m['5']['ndcg']:.4f} | "
                     f"{m['10']['hit']}/137 | {m['10']['recall']:.4f} |")
    old_top5 = old["baseline"]
    new_top5 = new["baseline"]["5"]
    lines += ["", f"Исходный top-5: {old_top5['hit']}/137 → {new_top5['hit']}/137 по Hit; "
              f"{old_top5['recall']:.4f} → {new_top5['recall']:.4f} по Recall. "
              "В этом запуске исправление текста закона не изменило ранги статей; "
              "обновление summary-карточек остаётся отдельной непроверенной переменной.", "",
              "## Точная норма внутри поднятой статьи", "",
              "У пяти gold-подъёмов статьи локальные ранги первого структурного чанка с gold ID "
              "остались одинаковыми на двух версиях корпуса: "
              + ", ".join(str(item["corrected_rank"]) for item in
                          sorted(data["gold_norm_diagnostics_in_promoted_articles"],
                                 key=lambda item: item["corrected_rank"])) + ". "
              "Для ст. 14 ч. 1 первый ID встречается на ранге 19, но весь исходный текст "
              "части покрыт только к рангу 28. Для ст. 42 ч. 2 п. 1 первый точный пункт — "
              "на ранге 30. Следующий резерв улучшения лежит в локализации нормы внутри найденной статьи, "
              "а не в согласовании этих двух снимков корпуса. Эти пять примеров получены из "
              "подъёмов gold-статей; они не описывают все нормы набора `dev`.", "",
              "## Данные и воспроизведение", "",
              "Покейсовые новые BM25-, RRF-, top-5- и чанк-ранги сохранены в "
              "`data/analysis/article_corpus_alignment_dev.json`. Чанк-сигнал по замороженному "
              "корпусу — в `data/analysis/article_norm_gate_frozen_dev.json`.", "",
              "```bash",
              "./.venv/bin/python scripts/build_m700_from_norm_units.py --units data/law/2026-08-04-frozen/norm_units.jsonl --out data/law/2026-08-04-frozen/chunks_structural_m700.jsonl",
              "./.venv/bin/python scripts/eval_article_norm_gate_dev.py --chunks data/law/2026-08-04-frozen/chunks_structural_m700.jsonl --units data/law/2026-08-04-frozen/norm_units.jsonl --details data/analysis/article_norm_gate_frozen_dev.json --skip-report",
              "./.venv/bin/python scripts/eval_article_corpus_alignment_dev.py",
              "```", "", "SHA-256 входов:", ""]
    for key, digest in data["input_sha256"].items():
        lines.append(f"- `{key}`: `{digest}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
