#!/usr/bin/env python3
"""Select one exact source norm per part from the frozen top-100 norm pool.

This is a diagnostic second-stage selector. It does not read gold while
ranking, change article retrieval, or invoke the answer generator.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import tokenize
from index.chunking_roles import covered_fraction
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.norm_catalog import part_lead
from index.norm_selector import local_rrf, one_per_part, part_id
from schemas.corpus import Chunk
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_norm_catalog_pool_dev_v2 as catalog_pool
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

ANALYSIS = hierarchy.ANALYSIS
TRACE = ANALYSIS / "norm_selector_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/norm_selector_dev_gold_v2.md"
METHODS = ("flat", "first_per_part", "exact_bm25", "cue_bm25",
           "exact_dense", "cue_dense", "local_rrf", "lead_bm25", "prior_lead_rrf")
CUTOFFS = (1, 3, 5, 10, 20)


def quote(norm_id: str, units: dict) -> Chunk:
    unit = units[norm_id]
    if unit.level not in ("part", "point"):
        raise ValueError(f"not an exact norm: {norm_id}")
    return Chunk(chunk_id="exact_source:" + norm_id, edition_id=unit.edition_id,
                 chunking=unit.level, text=unit.text, char_start=unit.char_start,
                 char_end=unit.char_end, norm_ids=[norm_id])


def run() -> dict:
    queries, cases, _, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    catalog_pool.verify_saved_state(json.loads(catalog_pool.TRACE.read_text(encoding="utf-8")))
    previous = json.loads(catalog_pool.TRACE.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_pool.CATALOG.read_text(encoding="utf-8"))
    by_case = {case["case_id"]: case for case in cases}
    gold_by_case = {case_id: gold for case_id, case in by_case.items()
                    if base.gold_cohort(gold := base.resolved_gold_units(case, units)) == "all_specific"}
    if len(gold_by_case) != 129 or sum(map(len, gold_by_case.values())) != 164:
        raise ValueError("audited dev v2 cohort changed")
    query_by_case = {row["case_id"]: base.paired_queries(row["blind_query"])["argument_claim"]
                     for row in queries if row["case_id"] in gold_by_case}
    if set(query_by_case) != set(gold_by_case):
        raise ValueError("query cohort changed")
    exact_views = catalog["views"]["exact"]
    cue_views = catalog["views"]["source_cue"]
    exact_ids = [view["norm_ids"][0] for view in exact_views]
    cue_ids = [view["norm_ids"][0] for view in cue_views]
    if exact_ids != cue_ids or len(set(exact_ids)) != len(exact_ids):
        raise ValueError("catalog view IDs are not aligned")
    by_id = {norm_id: i for i, norm_id in enumerate(exact_ids)}
    exact_bm25 = BM25Okapi([tokenize(view["text"]) or ["_empty"] for view in exact_views])
    cue_bm25 = BM25Okapi([tokenize(view["text"]) or ["_empty"] for view in cue_views])
    children = defaultdict(list)
    for unit in units.values():
        if unit.level == "point" and not unit.is_repealed:
            children[unit.parent_norm_id].append(unit)
    lead_texts = [part_lead(units[norm_id], children[norm_id])
                  if units[norm_id].level == "part" else units[norm_id].text
                  for norm_id in exact_ids]
    lead_bm25 = BM25Okapi([tokenize(text) or ["_empty"] for text in lead_texts])
    encoder = SentenceTransformerEncoder(str(ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    m700 = DenseIndex.load_cached(chunks, encoder, cache_dir=ANALYSIS / "dense_exact_norm_m700",
                                  model_name=DENSE_MODEL, max_chunk=700)
    if m700 is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    cue_chunks = [Chunk(chunk_id=view["view_id"], edition_id=next(iter(units.values())).edition_id,
                        chunking="window", text=view["text"], char_start=0, char_end=0,
                        norm_ids=view["norm_ids"]) for view in cue_views]
    cue_dense = DenseIndex.load_cached(cue_chunks, encoder,
                                       cache_dir=catalog_pool.CUE_CACHE,
                                       model_name=DENSE_MODEL, max_chunk=0)
    if cue_dense is None:
        raise FileNotFoundError("frozen source-cue dense cache missing")
    exact_sources = catalog_pool.source_chunk_indices(
        [catalog_pool.NormSearchView(**{**view, "norm_ids": tuple(view["norm_ids"])})
         for view in exact_views], chunks, units)
    case_ids = sorted(gold_by_case)
    query_vectors = normalize(encoder.encode([query_by_case[case_id] for case_id in case_ids],
                                             prefix=DENSE_QUERY_PREFIX))
    prior_rankings = {row["case_id"]: row for row in previous["rankings"]}
    prior_rows = {(row["case_id"], row["gold_norm_id"]): row for row in previous["rows"]
                  if row["method"] == "plus_refs"}
    rows, rankings = [], []
    for case_id, vector in zip(case_ids, query_vectors, strict=True):
        pool = prior_rankings[case_id]["top100"]["plus_refs"]
        if len(pool) != 100 or len(set(pool)) != 100 or set(pool) - set(by_id):
            raise ValueError(f"candidate pool changed: {case_id}")
        tokens = tokenize(query_by_case[case_id])
        lexical = {
            "exact_bm25": exact_bm25.get_scores(tokens),
            "cue_bm25": cue_bm25.get_scores(tokens),
            "lead_bm25": lead_bm25.get_scores(tokens),
        }
        m700_scores = m700._vectors @ vector
        dense_exact = np.asarray([max(float(m700_scores[i]) for i in indices)
                                  for indices in exact_sources], dtype=np.float32)
        dense_cue = cue_dense._vectors @ vector
        scores = {name: {norm_id: float(values[by_id[norm_id]]) for norm_id in pool}
                  for name, values in {**lexical, "exact_dense": dense_exact,
                                       "cue_dense": dense_cue}.items()}
        prior_scores = {norm_id: float(len(pool) - rank) for rank, norm_id in enumerate(pool)}
        fused = local_rrf(pool, [scores[name] for name in
                                 ("exact_bm25", "cue_bm25", "exact_dense", "cue_dense")])
        prior_lead = local_rrf(pool, [prior_scores, scores["lead_bm25"]])
        orders = {"flat": pool, "first_per_part": one_per_part(pool)}
        orders.update({name: one_per_part(pool, scores[name]) for name in scores})
        orders["local_rrf"] = one_per_part(pool, fused)
        orders["prior_lead_rrf"] = one_per_part(pool, prior_lead)
        if set(orders) != set(METHODS):
            raise ValueError("selector methods differ")
        groups = {part_id(norm_id) for norm_id in pool}
        if any(len(order) != len(groups) or {part_id(norm_id) for norm_id in order} != groups
               for name, order in orders.items() if name != "flat"):
            raise ValueError(f"selector changed region universe: {case_id}")
        case_ranking = {"case_id": case_id, "pool100": pool,
                        "part_count": len(groups), "methods": {}}
        for name, order in orders.items():
            top = order[:base.MAX_CHUNKS]
            packed = base.budget_pack([quote(norm_id, units) for norm_id in order])
            packed_ids = [chunk.norm_ids[0] for chunk in packed]
            case_ranking["methods"][name] = {
                "top20": top, "packed_ids": packed_ids,
                "packed_tokens": sum(max(1, (len(chunk.text) + 2) // 3) for chunk in packed),
                "selected_source_text": [units[norm_id].text for norm_id in top],
            }
            if len(top) > 20 or len(packed) > 20 or case_ranking["methods"][name]["packed_tokens"] > 3000:
                raise ValueError(f"evidence budget exceeded: {case_id}/{name}")
            selected_by_part = {part_id(norm_id): norm_id for norm_id in order}
            for gold in gold_by_case[case_id]:
                previous_row = prior_rows[case_id, gold.norm_id]
                rank = order.index(gold.norm_id) + 1 if gold.norm_id in order else None
                same_part = selected_by_part.get(part_id(gold.norm_id))
                rows.append({"case_id": case_id, "case_group_id": by_case[case_id]["case_group_id"],
                             "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                             "article_rank": previous_row["article_rank"],
                             "pool100_rank": pool.index(gold.norm_id) + 1 if gold.norm_id in pool else None,
                             "method": name, "selected_rank": rank,
                             "top20_hit": rank is not None and rank <= 20,
                             "strict_budget_hit": gold.norm_id in packed_ids,
                             "hier_budget_hit": any(catalog_pool.match(gold, norm_id, units)
                                                    for norm_id in packed_ids),
                             "source_coverage": covered_fraction(packed, (gold.char_start, gold.char_end)),
                             "same_part_selected_id": same_part,
                             "same_part_selected_text": units[same_part].text[:400] if same_part else None})
        rankings.append(case_ranking)
    if len(rows) != len(METHODS) * 164 or len(rankings) != 129:
        raise ValueError("incomplete selector evaluation")
    return {"meta": {"schema_version": 1, "split": "dev", "gold_version": "claim_specific_dev_v2",
                     "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "pool_trace_sha256": base.sha256(catalog_pool.TRACE),
                     "catalog_sha256": base.sha256(catalog_pool.CATALOG),
                     "model": DENSE_MODEL, "query_variant": "argument_claim",
                     "pool_limit": 100, "max_quotes": base.MAX_CHUNKS,
                     "token_budget": base.TOKEN_BUDGET,
                     "methods": list(METHODS)}, "rows": rows, "rankings": rankings}


def report(state: dict) -> str:
    by_method = {name: [row for row in state["rows"] if row["method"] == name]
                 for name in METHODS}
    pool = by_method["flat"]
    ceiling = sum(row["article_rank"] <= 10 for row in pool)
    pool100 = sum(row["pool100_rank"] is not None for row in pool)
    if ceiling != 149 or pool100 != 123:
        raise ValueError("frozen candidate ceilings changed")
    regions_by_case = {row["case_id"]: {part_id(norm_id) for norm_id in row["pool100"]}
                       for row in state["rankings"]}
    region_ceiling = sum(row["article_rank"] <= 10
                         and part_id(row["gold_norm_id"]) in regions_by_case[row["case_id"]]
                         for row in pool)
    lines = ["# Выбор одной точной нормы внутри найденной части · dev gold v2", "",
             "Вход: неизменный top-10 статей и первые 100 `norm_id` метода `plus_refs` "
             "из каталога норм. В среднем это не 100 независимых мест: кандидаты "
             "сгруппированы по части закона. Селектор оставляет одну часть или один пункт "
             "из каждой группы. Очередность групп задаёт исходный пул, выбор внутри "
             "группы — указанный метод. Итоговая цитата берётся строго из исходного "
             "текста выбранной нормы; `source_cue` и окна не цитируются. Gold используется "
             "только после выбора для оценки.", "",
             f"Потолок по статье: {ceiling}/164. Gold ID в пуле 100: {pool100}/164 "
             f"({pool100}/{ceiling} при найденной статье). Найденная часть содержит "
             f"gold-норму в {region_ceiling}/{ceiling} случаях; у "
             f"{region_ceiling - pool100} из них точный ID не вошёл в первые 100. "
             f"Медиана групп в пуле: "
             f"{statistics.median(row['part_count'] for row in state['rankings']):g}.", "",
             "`flat` — исходный порядок 100 ID без выбора; `first_per_part` — первый "
             "ID в каждой части. Остальные методы выбирают внутри части по точному "
             "тексту или карточке, BM25 или dense. `local_rrf` объединяет четыре "
             "локальных ранга равными весами без обучения. `lead_bm25` сравнивает "
             "пункт с собственным текстом, а часть — только с вводной фразой до "
             "первого пункта. `prior_lead_rrf` объединяет этот сигнал с исходным "
             "рангом кандидата равными весами.", "",
             "| Метод | Строгий ID @1 | @3 | @5 | @10 | @20 | Цитата в 3000 токенах | "
             "Иерархическое попадание | Полное покрытие интервала | Все нормы кейса |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in METHODS:
        sample = by_method[name]
        hit_counts = [sum(row["selected_rank"] is not None and row["selected_rank"] <= k
                          for row in sample) for k in CUTOFFS]
        strict = sum(row["strict_budget_hit"] for row in sample)
        hier = sum(row["hier_budget_hit"] for row in sample)
        coverage = sum(row["source_coverage"] >= 0.999999 for row in sample)
        by_case = defaultdict(list)
        for row in sample:
            by_case[row["case_id"]].append(row)
        all_cases = sum(all(row["strict_budget_hit"] for row in group)
                        for group in by_case.values())
        lines.append(f"| `{name}` | " + " | ".join(f"{n}/164" for n in hit_counts) +
                     f" | {strict}/164 | {hier}/164 | {coverage}/164 | {all_cases}/129 |")
    lookup = {name: {(row["case_id"], row["gold_norm_id"]): row for row in sample}
              for name, sample in by_method.items()}
    lines += ["", "## Парные изменения относительно `flat`", "",
              "Плюс и минус учитывают те же кейсы и тот же пул кандидатов. "
              "Бюджет: максимум 20 полных исходных цитат и 3000 оценочных токенов.", "",
              "| Метод | + ID @20 | − ID @20 | + бюджет | − бюджет |",
              "|---|---:|---:|---:|---:|"]
    for name in METHODS[1:]:
        gains20 = losses20 = gains_budget = losses_budget = 0
        for key, old in lookup["flat"].items():
            new = lookup[name][key]
            gains20 += new["top20_hit"] and not old["top20_hit"]
            losses20 += old["top20_hit"] and not new["top20_hit"]
            gains_budget += new["strict_budget_hit"] and not old["strict_budget_hit"]
            losses_budget += old["strict_budget_hit"] and not new["strict_budget_hit"]
        lines.append(f"| `{name}` | {gains20} | {losses20} | {gains_budget} | {losses_budget} |")
    best = max(METHODS[1:], key=lambda name: (sum(row["strict_budget_hit"] for row in by_method[name]),
                                               sum(row["top20_hit"] for row in by_method[name])))
    reasons = Counter()
    for row in by_method[best]:
        if row["article_rank"] > 10:
            reason = "Статья вне top-10"
        elif row["pool100_rank"] is None:
            reason = "Gold ID вне пула 100"
        elif row["same_part_selected_id"] != row["gold_norm_id"]:
            reason = "Внутри части выбран другой ID"
        elif not row["top20_hit"]:
            reason = "Выбранный ID ниже top-20"
        elif not row["strict_budget_hit"]:
            reason = "Полная цитата не вошла в бюджет"
        else:
            reason = "Точная цитата вошла в бюджет"
        reasons[reason] += 1
    lines += ["", f"## Причины потерь для `{best}`", "",
              "Этапы взаимоисключающие; для каждой gold-нормы указан первый барьер.", "",
              "| Причина | Норм |", "|---|---:|"]
    for reason in ("Статья вне top-10", "Gold ID вне пула 100",
                   "Внутри части выбран другой ID", "Выбранный ID ниже top-20",
                   "Полная цитата не вошла в бюджет", "Точная цитата вошла в бюджет"):
        lines.append(f"| {reason} | {reasons[reason]} |")
    wrong = [row for row in by_method[best]
             if row["pool100_rank"] is not None
             and row["same_part_selected_id"] != row["gold_norm_id"]]
    wrong_points = sum(row["gold_level"] == "point" for row in wrong)
    point_to_parent = sum(row["gold_level"] == "point"
                          and row["same_part_selected_id"] == part_id(row["gold_norm_id"])
                          for row in wrong)
    dense_parent = sum(row["gold_level"] == "point"
                       and row["same_part_selected_id"] == part_id(row["gold_norm_id"])
                       for row in by_method["exact_dense"]
                       if row["pool100_rank"] is not None)
    lines += ["", "## Интерпретация", "",
              f"Для `{best}` {len(wrong)} gold ID есть в пуле, но выбран другой "
              f"ID той же части; {wrong_points} из них — пункты, "
              f"{point_to_parent} раза выбран родитель вместо пункта. `exact_dense` "
              f"выбирает родителя вместо gold-пункта {dense_parent} раз: длинная часть "
              "содержит слова всех дочерних пунктов и получает сильный score. "
              "У простого первого ID противоположная проблема: сильная ссылка "
              "поднимает п. 1 ч. 2 ст. 42 даже в кейсах, где нужен соседний п. 4. "
              "Жёсткое свёртывание до одной нормы преждевременно.", "",
              "Это точный выбор одной нормы по запросу, а не проверка юридической "
              "правильности ответа генератора. Одна норма на часть ограничивает "
              "случаи, где жалоба требует несколько пунктов одной части; в этих "
              "129 кейсах таких gold-комбинаций нет. Оценка полного покрытия "
              "считает исходные символьные интервалы, а не идентичность норм, и не даёт кредит за соседний "
              "пункт. Для частей полный исходный текст может быть длиннее бюджета. "
              "Выбор метода на dev требует последующей проверки на holdout.", "",
              "## Воспроизведение", "", "```bash",
              ".venv/bin/python scripts/eval_norm_selector_dev_v2.py",
              ".venv/bin/python scripts/eval_norm_selector_dev_v2.py --report-only",
              "```", "",
              "Покейсовые ID, выбранные полные цитаты, ранги и причины находятся "
              "в gitignored `data/analysis/norm_selector_dev_gold_v2.json`.", "",
              "SHA-256 входов:", ""]
    for key, digest in state["meta"]["input_sha256"].items():
        lines.append(f"- `{key}`: `{digest}`")
    lines += [f"- `audited_cases`: `{state['meta']['audited_cases_sha256']}`",
              f"- `pool_trace`: `{state['meta']['pool_trace_sha256']}`",
              f"- `catalog`: `{state['meta']['catalog_sha256']}`", ""]
    return "\n".join(lines)


def verify_saved_state(state: dict) -> None:
    _, _, _, _, _, meta = v2.load_audited(hierarchy.input_args())
    catalog_pool.verify_saved_state(json.loads(catalog_pool.TRACE.read_text(encoding="utf-8")))
    saved = state["meta"]
    if (saved["input_sha256"] != meta["input_sha256"]
            or saved["audited_cases_sha256"] != meta["audited_cases_sha256"]
            or saved["pool_trace_sha256"] != base.sha256(catalog_pool.TRACE)
            or saved["catalog_sha256"] != base.sha256(catalog_pool.CATALOG)):
        raise ValueError("saved selector trace differs from frozen inputs")


def main() -> None:
    report_only = "--report-only" in sys.argv[1:]
    if set(sys.argv[1:]) - {"--report-only"}:
        raise SystemExit("usage: eval_norm_selector_dev_v2.py [--report-only]")
    state = json.loads(TRACE.read_text(encoding="utf-8")) if report_only else run()
    if report_only:
        verify_saved_state(state)
    else:
        TRACE.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(report(state), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
