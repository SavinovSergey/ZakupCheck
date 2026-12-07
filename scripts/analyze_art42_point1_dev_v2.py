#!/usr/bin/env python3
"""Diagnose the art. 42 part 2 point 1 misses without changing retrieval."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

TRACE = hierarchy.ANALYSIS / "art42_point1_diagnostics_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/art42_point1_diagnostics_dev_gold_v2.md"
TARGET = "44FZ:2026-08-04:art.42:ch.2:p.1"
PARENT = "44FZ:2026-08-04:art.42:ch.2"


def ranks(scores: np.ndarray, indices: list[int]) -> list[int]:
    return base.ranked_indices(scores, indices)


def analyze() -> dict:
    queries, cases, _, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    hierarchy_state = json.loads(hierarchy.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(hierarchy_state)
    evidence_state = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if evidence_state["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE):
        raise ValueError("evidence and hierarchy traces differ")
    case_by_id = {row["case_id"]: row for row in cases}
    query_by_id = {row["case_id"]: row for row in queries}
    primary = {case_id for case_id, case in case_by_id.items()
               if base.gold_cohort(base.resolved_gold_units(case, units)) == "all_specific"
               and TARGET in {unit.norm_id for unit in base.resolved_gold_units(case, units)}}
    if len(primary) != 32:
        raise ValueError(f"expected 32 point-1 cases, got {len(primary)}")
    _, _, _, children = hierarchy.parent_units(chunks, units)
    indices = children[PARENT]
    if len(indices) != 7 or sum(TARGET in chunks[i].norm_ids for i in indices) != 1:
        raise ValueError("art. 42 part 2 m700 children changed")
    target_index = next(i for i in indices if TARGET in chunks[i].norm_ids)
    art42 = [chunk for chunk in chunks if article_key(chunk.norm_ids[0]) == "art.42"]
    local_bm25 = Bm25Index([chunks[i] for i in indices])
    encoder = SentenceTransformerEncoder(str(hierarchy.ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=hierarchy.ANALYSIS / "dense_exact_norm_m700",
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    case_ids = sorted(primary)
    query_texts = [base.paired_queries(query_by_id[case_id]["blind_query"])["argument_claim"]
                   for case_id in case_ids]
    vectors = normalize(encoder.encode(query_texts, prefix=DENSE_QUERY_PREFIX))
    parent_rows = {(row["case_id"], row["gold_norm_id"]): row for row in hierarchy_state["rows"]
                   if row["variant"] == "argument_claim" and row["method"] == "parent_lexical"}
    combined_rows = {(row["case_id"], row["gold_norm_id"]): row for row in evidence_state["rows"]
                     if row["variant"] == "argument_claim" and row["method"] == "combined"}
    rows = []
    for case_id, query, vector in zip(case_ids, query_texts, vectors, strict=True):
        lexical = local_bm25._bm25.get_scores(tokenize(query))
        dense_scores = dense._vectors @ vector
        bm25_order = [indices[j] for j in ranks(lexical, list(range(len(indices))))]
        dense_order = ranks(dense_scores, indices)
        fused = base.fuse_indices(dense_order, bm25_order)
        parent = parent_rows[(case_id, TARGET)]
        combined = combined_rows[(case_id, TARGET)]
        if parent["article_rank"] <= 10 and parent["local_child_rank"] != fused.index(target_index) + 1:
            raise ValueError(f"local RRF does not reproduce saved rank: {case_id}")
        if parent["article_rank"] > 10 and parent["local_child_rank"] is not None:
            raise ValueError(f"unexpected local rank outside article top-10: {case_id}")
        if combined["article_rank"] != parent["article_rank"]:
            raise ValueError(f"article rank changed: {case_id}")
        def summarize(order: list[int]) -> list[str]:
            return [chunks[i].chunk_id for i in order]
        row = {
            "case_id": case_id, "case_group_id": case_by_id[case_id]["case_group_id"],
            "article_rank": parent["article_rank"], "parent_rank": parent["parent_rank"],
            "referenced_art33_rank": parent["referenced_article_rank"],
            "bm25_rank": bm25_order.index(target_index) + 1,
            "dense_rank": dense_order.index(target_index) + 1,
            "local_rrf_rank": fused.index(target_index) + 1,
            "bm25_score": float(lexical[indices.index(target_index)]),
            "dense_score": float(dense_scores[target_index]),
            "bm25_order": summarize(bm25_order), "dense_order": summarize(dense_order),
            "local_rrf_order": summarize(fused),
            "combined_top20_hit": combined["top20_hit"],
            "combined_budget_hit": combined["budget_hit"],
            "own_chunk_top20": chunks[target_index].chunk_id in combined["selected_chunk_ids"],
            "own_chunk_budget": chunks[target_index].chunk_id in combined["budget_chunk_ids"],
            "full_part_top20": "full_part:" + PARENT in combined["selected_chunk_ids"],
            "full_part_budget": "full_part:" + PARENT in combined["budget_chunk_ids"],
            "combined_selected_chunk_ids": combined["selected_chunk_ids"],
            "combined_budget_chunk_ids": combined["budget_chunk_ids"],
            "query_excerpt": query[:350],
        }
        rows.append(row)
    return {"meta": {"split": "dev", "gold_version": "claim_specific_dev_v2",
                     "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "corpus_chunks": len(chunks), "art42_chunks": len(art42),
                     "art42_chunk_types": dict(Counter(chunk.chunking for chunk in art42)),
                     "parent_chars": len(units[PARENT].text),
                     "parent_diagnostic_tokens": (len(units[PARENT].text) + 2) // 3,
                     "child_chunks": [{"chunk_id": chunks[i].chunk_id,
                                       "norm_id": chunks[i].norm_ids[0],
                                       "chunking": chunks[i].chunking,
                                       "chars": len(chunks[i].text),
                                       "text": chunks[i].text} for i in indices]},
            "rows": rows}


def render(state: dict) -> str:
    rows, meta = state["rows"], state["meta"]
    if len(rows) != 32:
        raise ValueError("incomplete art. 42 point-1 analysis")
    top20 = sum(row["combined_top20_hit"] for row in rows)
    budget = sum(row["combined_budget_hit"] for row in rows)
    article = sum(row["article_rank"] <= 10 for row in rows)
    own_top20 = sum(row["own_chunk_top20"] for row in rows)
    own_budget = sum(row["own_chunk_budget"] for row in rows)
    full_top20 = sum(row["full_part_top20"] for row in rows)
    full_budget = sum(row["full_part_budget"] for row in rows)
    loss = Counter("article" if row["article_rank"] > 10 else
                   "ranking" if not row["combined_top20_hit"] else
                   "budget" if not row["combined_budget_hit"] else "found" for row in rows)
    lines = ["# Диагностика ст. 42 ч. 2 п. 1 · dev gold v2", "",
             "Срез: 32 метки в 30 группах кейсов, frozen article top-10, запрос `argument + claim`, "
             "текущий оценочный вариант `combined`. Gold нужен только для отбора и оценки 32 случаев; "
             "BM25, dense и RRF ранжируются по исходным запросам. Рабочий retrieval не менялся.", "",
             "## Где теряется пункт", "",
             "| Этап | Меток |", "|---|---:|",
             f"| Статья 42 в top-10 | {article}/32 |",
             f"| Evidence в top-20 | {top20}/32 |",
             f"| Evidence в бюджете | {budget}/32 |",
             f"| Собственный чанк `00708` в top-20 / бюджете | {own_top20}/32 / {own_budget}/32 |",
             f"| Полная ч. 2 в top-20 / бюджете | {full_top20}/32 / {full_budget}/32 |", "",
             f"Первая потеря: статья — {loss['article']}, общее ранжирование — {loss['ranking']}, "
             f"бюджет — {loss['budget']}; найдено — {loss['found']}. Уникальных групп: "
             f"{len({row['case_group_id'] for row in rows})}. Это частоты кейсов, а не 32 независимые нормы.", "",
             "## Что есть в корпусе", "",
             f"В ст. 42 m700 содержит {meta['art42_chunks']} чанка: "
             + ", ".join(f"{kind} — {n}" for kind, n in sorted(meta["art42_chunk_types"].items()))
             + ". Чанка целой ст. 42 или целой ч. 2 в m700 нет; отдельный родительский индекс "
             "содержит текст части. `window` означает техническое разбиение длинной нормы.", "",
             "| Пункт/фрагмент | Символов | Тип m700 | Текст или начало |",
             "|---|---:|---|---|"]
    for child in meta["child_chunks"]:
        label = child["norm_id"].split(":ch.2:")[-1]
        lines.append(f"| `{label}` (`{child['chunk_id'][-5:]}`) | {child['chars']} | "
                     f"{child['chunking']} | {child['text'][:110].replace('|', '/').replace(chr(10), ' ')} |")
    lines += ["", f"Полная ч. 2: {meta['parent_chars']} символов, "
              f"{meta['parent_diagnostic_tokens']} диагностических токена (оценка ceil(chars/3)). "
              "П. 1 — короткая отсылка к ст. 33; конкретные характеристики объекта закупки "
              "находятся в запросах и в содержательных соседних нормах.", "",
              "## Локальный поиск среди 7 чанков ч. 2", "",
              "| Метрика ранга п. 1 | BM25 | Dense | RRF |",
              "|---|---:|---:|---:|"]
    for k in (1, 3, 5):
        lines.append(f"| Top-{k} | " + " | ".join(
            f"{sum(row[field] <= k for row in rows)}/32"
            for field in ("bm25_rank", "dense_rank", "local_rrf_rank")) + " |")
    lines += ["| Медианный ранг | " + " | ".join(
        f"{statistics.median(row[field] for row in rows):g}"
        for field in ("bm25_rank", "dense_rank", "local_rrf_rank")) + " |", "",
        "| Чанк-соперник | Символов | BM25: первое место | Dense: первое место | RRF: первое место |",
        "|---|---:|---:|---:|---:|"]
    for child in meta["child_chunks"]:
        chunk_id = child["chunk_id"]
        lines.append(f"| `{child['norm_id'].split(':ch.2:')[-1]}` | {child['chars']} | "
                     + " | ".join(str(sum(row[field][0] == chunk_id for row in rows))
                                   for field in ("bm25_order", "dense_order", "local_rrf_order")) + " |")
    p1_id = next(child["chunk_id"] for child in meta["child_chunks"] if child["norm_id"] == TARGET)
    p3_id = next(child["chunk_id"] for child in meta["child_chunks"] if child["norm_id"].endswith(":p.3"))
    p3_beats = [sum(row[field].index(p3_id) < row[field].index(p1_id) for row in rows)
                for field in ("bm25_order", "dense_order", "local_rrf_order")]
    bm25_worse = sum(row["bm25_rank"] > row["dense_rank"] for row in rows)
    rank_misses = [row for row in rows if row["article_rank"] <= 10 and not row["combined_top20_hit"]]
    rank_patterns = Counter((row["parent_rank"] > 20, row["local_rrf_rank"] > 3)
                            for row in rank_misses)
    lines += ["", f"П. 3 опережает п. 1 в {p3_beats[0]}/32 BM25, {p3_beats[1]}/32 dense "
              f"и {p3_beats[2]}/32 локальных RRF. Его текст содержит запрет требований, "
              "ограничивающих число участников, поэтому совпадает с формулировками многих жалоб "
              "об ограничении конкуренции. У п. 1 только отсылка к описанию объекта закупки "
              "и ст. 33. Ранг BM25 у п. 1 хуже dense в " + str(bm25_worse) + "/32 запросах. "
              "Самый короткий п. 5 (20 символов) не занимает первое место ни разу: "
              "простая зависимость от длины здесь не объясняет порядок.", "",
              "Из 19 потерь на общем top-20 при найденной статье: "
              f"{rank_patterns[(False, False)]} — и часть ≤20, и пункт ≤3 локально, "
              f"{rank_patterns[(False, True)]} — часть ≤20, пункт глубже 3, "
              f"{rank_patterns[(True, True)]} — оба глубже этих порогов, "
              f"{rank_patterns[(True, False)]} — часть глубже 20 при пункте ≤3. "
              "Это диагностические пороги, а не взаимоисключающие причинные эксперименты."]
    found = [row for row in rows if row["combined_budget_hit"]]
    missed = [row for row in rows if not row["combined_budget_hit"] and row["article_rank"] <= 10]
    lines += ["", "Ранги базовой иерархии (у `combined` они могут измениться из-за моста и расширения): "
              f"медиана ранга части {statistics.median(row['parent_rank'] for row in rows if row['parent_rank'] is not None):g}, "
              f"медиана локального RRF {statistics.median(row['local_rrf_rank'] for row in rows):g}. "
              f"Среди найденных: часть {statistics.median(row['parent_rank'] for row in found):g}, "
              f"локальный чанк {statistics.median(row['local_rrf_rank'] for row in found):g}; "
              f"среди потерь при найденной статье: часть {statistics.median(row['parent_rank'] for row in missed):g}, "
              f"локальный чанк {statistics.median(row['local_rrf_rank'] for row in missed):g}.", "",
              "## Вывод по структуре и длине", "",
              "В текущей иерархии структурность уже участвует: отдельный ранг полной части, "
              "затем BM25+dense внутри части и обход по сумме рангов. Локальный ранг п. 1 "
              "и ранг части совместно определяют, попадёт ли он в общий top-20. "
              "Короткая отсылка п. 1 сама не содержит характеристик из жалоб; "
              "поэтому содержательные соседние пункты могут опережать её. "
              "Например, в `202600114959013323` жалоба о членстве в СРО и объекте закупки: "
              "ст. 42 на 5-м месте, ч. 2 — на 13-м, п. 1 локально второй и не проходит "
              "общий top-20. В `202600120047002343` п. 1 первый внутри части, "
              "но полная часть в top-20 стоит слишком поздно и не помещается в бюджет.", "",
              "Добавить длину и юридический уровень как признаки для отдельного измеримого опыта разумно. "
              "Но правило `статья > часть > пункт` само по себе здесь не поднимет п. 1: "
              "внутри ст. 42 нет конкурирующих чанков статьи или части, а целевая норма — пункт. "
              "Грубый приоритет более крупных блоков может потратить контекст на длинную часть "
              "и опустить точную цитату. BM25 уже нормализует длину документа; "
              "вес длины нужно оценивать с контролем точности и бюджета, а не считать причиной заранее.", "",
              "## Покейсовая таблица", "",
              "| Case ID | Группа | Ст. 42 | Ч. 2 | BM25 | Dense | RRF | Combined @20 | Бюджет |",
              "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for row in rows:
        lines.append(f"| `{row['case_id']}` | `{row['case_group_id']}` | {row['article_rank']} | "
                     f"{row['parent_rank'] or '—'} | {row['bm25_rank']} | {row['dense_rank']} | "
                     f"{row['local_rrf_rank']} | {'да' if row['combined_top20_hit'] else 'нет'} | "
                     f"{'да' if row['combined_budget_hit'] else 'нет'} |")
    lines += ["", "Полные локальные порядки, оценки BM25/dense, начало текста запроса и выбранные ID чанков "
              "сохранены в gitignored trace `data/analysis/art42_point1_diagnostics_dev_gold_v2.json`.", "",
              "## Воспроизведение", "", "```bash",
              ".venv/bin/python scripts/analyze_art42_point1_dev_v2.py", "```", "",
              "SHA-256 входов и исходных трасс:", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    for name in ("audited_cases_sha256", "hierarchy_trace_sha256", "evidence_trace_sha256"):
        lines.append(f"- `{name}`: `{meta[name]}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="render the saved trace without encoding")
    args = parser.parse_args()
    state = json.loads(TRACE.read_text(encoding="utf-8")) if args.report_only else analyze()
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        TRACE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(state), encoding="utf-8")
    print(f"{len(state['rows'])} cases; trace: {TRACE}; report: {REPORT}")


if __name__ == "__main__":
    main()
