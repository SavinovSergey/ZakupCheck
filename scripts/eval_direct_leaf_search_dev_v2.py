#!/usr/bin/env python3
"""Search exact point/leaf-part units across the frozen article top-10.

This is a dev-only diagnostic. The shortlist and gold cohort are frozen; gold
is used only after ranking. BM25 indexes complete legal units, while dense
reuses the existing m700 vectors (maximum over chunks of the same unit).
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
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from schemas.corpus import Chunk
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy
from scripts import eval_parent_child_late_evidence_dev_v2 as late

TRACE = hierarchy.ANALYSIS / "direct_leaf_search_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/direct_leaf_search_dev_gold_v2.md"
METHODS = ("combined", "leaf_bm25", "leaf_dense", "leaf_rrf")
MAX_EXACT_CHARS = 700


def build_leaves(units: dict, chunks: list[Chunk]) -> tuple[list, list[list[int]], dict[str, int]]:
    point_parents = {unit.parent_norm_id for unit in units.values()
                     if unit.level == "point" and not unit.is_repealed}
    leaves = [unit for unit in sorted(units.values(), key=lambda item: item.order)
              if not unit.is_repealed and unit.text.strip()
              and (unit.level == "point" or (unit.level == "part" and unit.norm_id not in point_parents))]
    by_norm = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for norm_id in chunk.norm_ids:
            by_norm[norm_id].append(i)
    indices = []
    for unit in leaves:
        found = by_norm[unit.norm_id]
        if not found:
            raise ValueError(f"leaf without m700 evidence: {unit.norm_id}")
        indices.append(found)
    return leaves, indices, {unit.norm_id: i for i, unit in enumerate(leaves)}


def evidence_chunk(unit, source_indices: list[int], chunks: list[Chunk],
                   dense_scores: np.ndarray) -> Chunk:
    if len(unit.text) <= MAX_EXACT_CHARS:
        return Chunk(chunk_id="exact_leaf:" + unit.norm_id, edition_id=unit.edition_id,
                     chunking=unit.level, text=unit.text, char_start=unit.char_start,
                     char_end=unit.char_end, norm_ids=[unit.norm_id])
    # Keep a legal m700 window for long units; never claim full-text coverage.
    index = min(source_indices, key=lambda i: (-float(dense_scores[i]), i))
    return chunks[index]


def label(case: dict, gold, method: str, ranked: list[Chunk], packed: list[Chunk],
          units: dict, article_rank: int, leaf_rank: int | None,
          local_leaf_rank: int | None) -> dict:
    selected = ranked[:base.MAX_CHUNKS]
    rank = next((i for i, chunk in enumerate(ranked, 1)
                 if base.is_match(gold, chunk, units)), None)
    return {
        "case_id": case["case_id"], "case_group_id": case["case_group_id"],
        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
        "article_rank": article_rank, "method": method,
        "leaf_rank": leaf_rank, "local_leaf_rank": local_leaf_rank,
        "evidence_rank": rank,
        "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
        "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
        "matched_text": next((chunk.text for chunk in packed
                              if base.is_match(gold, chunk, units)), None),
        "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
        "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
    }


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    previous = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(json.loads(hierarchy.TRACE.read_text(encoding="utf-8")))
    if (previous["meta"]["input_sha256"] != meta["input_sha256"]
            or previous["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]
            or previous["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)):
        raise ValueError("frozen combined evidence trace differs")
    cases_by_id = {case["case_id"]: case for case in cases}
    primary = {case_id: gold for case_id, case in cases_by_id.items()
               if base.gold_cohort(gold := base.resolved_gold_units(case, units)) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev cohort changed")
    frozen = {(row["case_id"], row["gold_norm_id"]): row for row in previous["rows"]
              if row["variant"] == "argument_claim" and row["method"] == "combined"}
    if len(frozen) != 164:
        raise ValueError("combined baseline incomplete")
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    leaves, leaf_source_indices, _ = build_leaves(units, chunks)
    by_article = defaultdict(list)
    for i, unit in enumerate(leaves):
        by_article[base.article_key(unit.norm_id)].append(i)
    lexical_docs = []
    for unit in leaves:
        article_id = unit.norm_id.split(":ch.", 1)[0]
        title = units[article_id].title or "" if article_id in units else ""
        lexical_docs.append(tokenize(title + " " + unit.text) or ["_empty"])
    bm25 = BM25Okapi(lexical_docs)
    encoder = SentenceTransformerEncoder(str(hierarchy.ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder,
                                   cache_dir=hierarchy.ANALYSIS / "dense_exact_norm_m700",
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    query_by_id = {row["case_id"]: base.paired_queries(row["blind_query"])["argument_claim"]
                   for row in queries if row["case_id"] in primary}
    if set(query_by_id) != set(primary):
        raise ValueError("query IDs differ from primary cohort")
    case_ids = sorted(primary)
    vectors = normalize(encoder.encode([query_by_id[case_id] for case_id in case_ids],
                                       prefix=DENSE_QUERY_PREFIX))
    rows, packs = [], []
    for case_id, vector in zip(case_ids, vectors, strict=True):
        case = cases_by_id[case_id]
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        if len(article_order[:10]) != 10:
            raise ValueError(f"article shortlist incomplete: {case_id}")
        candidate_indices = sorted({i for article in article_order[:10] for i in by_article[article]})
        lexical = bm25.get_scores(tokenize(query_by_id[case_id]))
        chunk_dense = dense._vectors @ vector
        leaf_dense = np.array([max(float(chunk_dense[i]) for i in indices)
                               for indices in leaf_source_indices], dtype=np.float32)
        bm25_order = base.ranked_indices(lexical, candidate_indices)
        dense_order = base.ranked_indices(leaf_dense, candidate_indices)
        orders = {"leaf_bm25": bm25_order, "leaf_dense": dense_order,
                  "leaf_rrf": base.fuse_indices(dense_order, bm25_order)}
        reference = frozen[case_id, primary[case_id][0].norm_id]
        combined = [late.source_chunk(chunk_id, chunks_by_id, units)
                    for chunk_id in reference["selected_chunk_ids"]]
        if [chunk.chunk_id for chunk in base.budget_pack(combined)] != reference["budget_chunk_ids"]:
            raise ValueError(f"combined budget differs: {case_id}")
        rankings = {"combined": combined}
        for method, order in orders.items():
            rankings[method] = [evidence_chunk(leaves[i], leaf_source_indices[i], chunks, chunk_dense)
                                for i in order]
        for method in METHODS:
            ranked = rankings[method]
            packed = base.budget_pack(ranked)
            if len(packed) > 20 or sum(late.cost(chunk) for chunk in packed) > 3000:
                raise ValueError(f"budget exceeded: {case_id}/{method}")
            packs.append({"case_id": case_id, "method": method,
                          "candidate_leaves": len(candidate_indices),
                          "selected_chunk_ids": [chunk.chunk_id for chunk in ranked[:20]],
                          "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
                          "packed_cost": sum(late.cost(chunk) for chunk in packed)})
            for gold in primary[case_id]:
                article = base.article_key(gold.norm_id)
                article_rank = article_order.index(article) + 1
                leaf_rank = None
                local_rank = None
                if method in orders:
                    leaf_rank = next((rank for rank, chunk in enumerate(ranked, 1)
                                      if base.is_match(gold, chunk, units)), None)
                    if leaf_rank is not None:
                        local_rank = sum(base.article_key(leaves[i].norm_id) == article
                                         for i in orders[method][:leaf_rank])
                row = label(case, gold, method, ranked, packed, units, article_rank,
                            leaf_rank, local_rank)
                if method == "combined":
                    old = frozen[case_id, gold.norm_id]
                    for field in ("top20_hit", "budget_hit", "strict_budget_hit",
                                  "coverage_budget", "selected_chunk_ids", "budget_chunk_ids"):
                        if row[field] != old[field]:
                            raise ValueError(f"combined differs: {case_id}/{gold.norm_id}/{field}")
                rows.append(row)
    if len(rows) != 164 * len(METHODS) or len(packs) != 129 * len(METHODS):
        raise ValueError("incomplete evaluation")
    return {"meta": {"schema_version": 1, "split": "dev", "gold_version": "claim_specific_dev_v2",
                     "input_sha256": meta["input_sha256"],
                     "audited_cases_sha256": meta["audited_cases_sha256"],
                     "evidence_trace_sha256": base.sha256(evidence.TRACE),
                     "article_ranking_sha256": base.sha256(hierarchy.input_args().article_ranking),
                     "m700_cache": str(hierarchy.ANALYSIS / "dense_exact_norm_m700"),
                     "query_variant": "argument_claim", "max_chunks": base.MAX_CHUNKS,
                     "token_budget": base.TOKEN_BUDGET,
                     "max_exact_chars": MAX_EXACT_CHARS,
                     "leaf_count": len(leaves),
                     "leaf_levels": dict(Counter(unit.level for unit in leaves)),
                     "methods": list(METHODS)}, "rows": rows, "packs": packs}


def report(state: dict) -> str:
    by_method = {method: [row for row in state["rows"] if row["method"] == method]
                 for method in METHODS}
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in by_method["combined"]}
    lines = ["# Прямой поиск точных пунктов во всех выбранных статьях · dev gold v2", "",
             "Сохранены фиксированные top-10 статей и запрос `argument_claim`. Индексируются все "
             "пункты и части без пунктов из тех же статей. BM25 оценивает полный текст нормы с заголовком "
             "статьи; dense использует максимальный score старых m700 чанков той же нормы. "
             "RRF объединяет эти два порядка. Короткий результат (≤700 символов) передаётся "
             "дословным полным текстом нормы; длинный — его лучшим m700 чанком. "
             "Gold применяется только после ранжирования. База `combined` восстановлена из "
             "зафиксированного trace. Бюджет 20 блоков / 3000 оценочных токенов. "
             "Генератор, holdout и рабочий pipeline не затронуты.", "",
             "| Метод | Норм @20 | Норм в бюджете | Все нормы кейса | Строгий ID | Среднее покрытие | + / − к базе |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        sample = by_method[method]
        item = hierarchy.summary(sample)
        lookup = {(row["case_id"], row["gold_norm_id"]): row for row in sample}
        gains = sum(not old["budget_hit"] and lookup[key]["budget_hit"] for key, old in baseline.items())
        losses = sum(old["budget_hit"] and not lookup[key]["budget_hit"] for key, old in baseline.items())
        lines.append(f"| `{method}` | {item['top20']}/164 | {item['budget']}/164 | "
                     f"{item['all_cases']}/129 | {item['strict']}/164 | "
                     f"{item['mean_coverage']:.3f} | +{gains} / −{losses} |")
    lines += ["", "По уровням нормы: 58 частей и 106 пунктов. Чистый leaf-поиск "
              "не улучшает общую метрику: отдельный direct dense находит 11 ранее пропущенных норм, "
              "но теряет 21 найденную базой. Генератор для этого варианта не запускался.", "",
              "| Метод | @1 | @3 | @5 | @10 | @20 | Части в бюджете | Пункты в бюджете |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        sample = by_method[method]
        cutoffs = [sum(row["evidence_rank"] is not None and row["evidence_rank"] <= k
                       for row in sample) for k in (1, 3, 5, 10, 20)]
        parts = sum(row["budget_hit"] for row in sample if row["gold_level"] == "part")
        points = sum(row["budget_hit"] for row in sample if row["gold_level"] == "point")
        lines.append(f"| `{method}` | " + " | ".join(f"{count}/164" for count in cutoffs)
                     + f" | {parts}/58 | {points}/106 |")
    deep = [row for row in by_method["combined"]
            if row["article_rank"] <= 10 and not row["top20_hit"]]
    lines += ["", f"Исходные потери после выбора статьи: **{len(deep)}** норм без чанка "
              "в общем top-20. Потерь из-за статьи вне top-10: "
              f"**{sum(row['article_rank'] > 10 for row in by_method['combined'])}**.", "",
              "| Метод | В локальном top-3 из 65 | В локальном top-5 | В локальном top-10 | В общем top-20 |",
              "|---|---:|---:|---:|---:|"]
    if len(deep) != 65:
        raise ValueError(f"frozen top-20 loss count changed: {len(deep)}")
    for method in METHODS[1:]:
        lookup = {(row["case_id"], row["gold_norm_id"]): row for row in by_method[method]}
        candidate = [lookup[row["case_id"], row["gold_norm_id"]] for row in deep]
        local = [sum(row["local_leaf_rank"] is not None and row["local_leaf_rank"] <= k
                     for row in candidate) for k in (3, 5, 10)]
        global20 = sum(row["top20_hit"] for row in candidate)
        lines.append(f"| `{method}` | {local[0]}/65 | {local[1]}/65 | "
                     f"{local[2]}/65 | {global20}/65 |")
    lines += ["", "## Где теряются пункты", "",
              "При найденной статье: локальный ранг показывает положение среди норм именно этой статьи; "
              "глобальный — среди норм всех десяти статей. Для нормы уровня части допустим её дочерний пункт.", "",
              "| Метод | Вне top-10 статей | Локально ≤3, глобально >20 | Локально >3 | Нет допустимого leaf-кандидата |",
              "|---|---:|---:|---:|---:|"]
    for method in METHODS[1:]:
        sample = by_method[method]
        article_miss = sum(row["article_rank"] > 10 for row in sample)
        local_good_global_bad = sum(row["article_rank"] <= 10 and row["local_leaf_rank"] is not None
                                    and row["local_leaf_rank"] <= 3
                                    and (row["leaf_rank"] or 10**9) > 20 for row in sample)
        local_deep = sum(row["article_rank"] <= 10 and row["local_leaf_rank"] is not None
                         and row["local_leaf_rank"] > 3 for row in sample)
        no_leaf = sum(row["article_rank"] <= 10 and row["leaf_rank"] is None for row in sample)
        lines.append(f"| `{method}` | {article_miss} | {local_good_global_bad} | {local_deep} | {no_leaf} |")
    lines += ["", "## Парная оценка по группам кейсов", ""]
    case_ids = sorted({row["case_id"] for row in baseline.values()})
    group_ids = [next(row["case_group_id"] for row in by_method["combined"]
                      if row["case_id"] == case_id) for case_id in case_ids]
    for method in METHODS[1:]:
        lookup = {(row["case_id"], row["gold_norm_id"]): row for row in by_method[method]}
        old_values = [statistics.mean(row["budget_hit"] for row in by_method["combined"]
                                      if row["case_id"] == case_id) for case_id in case_ids]
        new_values = [statistics.mean(lookup[case_id, row["gold_norm_id"]]["budget_hit"]
                                      for row in by_method["combined"] if row["case_id"] == case_id)
                      for case_id in case_ids]
        interval = paired_group_bootstrap(old_values, new_values, group_ids, samples=3000)
        lines.append(f"- `{method}`: Δ доли норм на кейс {interval.mean_delta:+.3f}, "
                     f"95% ДИ [{interval.low:+.3f}, {interval.high:+.3f}].")
    lines += ["", "## Изменения по нормам", "",
              "| Метод | Норма | Новых | Потерь |", "|---|---|---:|---:|"]
    for method in METHODS[1:]:
        changes = defaultdict(lambda: [0, 0])
        for row in by_method[method]:
            old = baseline[row["case_id"], row["gold_norm_id"]]
            if row["budget_hit"] != old["budget_hit"]:
                changes[row["gold_norm_id"]][0 if row["budget_hit"] else 1] += 1
        for norm, (gain, loss) in sorted(changes.items(), key=lambda item: (-sum(item[1]), item[0])):
            lines.append(f"| `{method}` | `{norm}` | {gain} | {loss} |")
    dense = by_method["leaf_dense"]
    lines += ["", "## Статья 42", "",
              "У коротких отсылочных пунктов поиск по одному тексту нормы остаётся слабым. "
              "Локальный ранг ниже — ранг пункта среди листовых норм ст. 42 при dense; "
              "медиана считается по кейсам, где статья попала в top-10.", "",
              "| Норма | Кейсов со статьёй в top-10 | Медиана локального ранга | Медиана общего ранга | В бюджете |",
              "|---|---:|---:|---:|---:|"]
    for suffix in ("ch.2:p.1", "ch.2:p.3", "ch.2:p.4"):
        sample = [row for row in dense if row["gold_norm_id"].endswith("art.42:" + suffix)
                  and row["article_rank"] <= 10]
        if sample:
            lines.append(f"| `ст. 42 {suffix}` | {len(sample)} | "
                         f"{statistics.median(row['local_leaf_rank'] for row in sample):g} | "
                         f"{statistics.median(row['leaf_rank'] for row in sample):g} | "
                         f"{sum(row['budget_hit'] for row in sample)}/{len(sample)} |")
    lines += ["", "Следующий отдельный опыт: сохранять сильные родительские блоки базы "
              "и передавать глубоко найденные кандидаты из статьи в общий отбор. "
              "Подбирать квоты и порядок только на dev с парным учётом групп кейсов."]
    lines += ["", "## Воспроизведение", "", "```bash",
              ".venv/bin/python scripts/eval_direct_leaf_search_dev_v2.py", "```", "",
              "Покейсовый trace с рангами, ID выбранных блоков и найденным текстом: "
              "`data/analysis/direct_leaf_search_dev_gold_v2.json` (gitignored).", "",
              "SHA-256 входов:", ""]
    for name, digest in state["meta"]["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- `audited_cases`: `{state['meta']['audited_cases_sha256']}`",
              f"- `combined_trace`: `{state['meta']['evidence_trace_sha256']}`", ""]
    return "\n".join(lines)


def verify_saved_state(state: dict) -> None:
    _, _, _, _, _, meta = v2.load_audited(hierarchy.input_args())
    saved = state["meta"]
    if (saved["input_sha256"] != meta["input_sha256"]
            or saved["audited_cases_sha256"] != meta["audited_cases_sha256"]
            or saved["evidence_trace_sha256"] != base.sha256(evidence.TRACE)
            or saved["article_ranking_sha256"] != base.sha256(hierarchy.input_args().article_ranking)):
        raise ValueError("saved direct-leaf trace differs from frozen inputs")


def main() -> None:
    report_only = "--report-only" in sys.argv[1:]
    if set(sys.argv[1:]) - {"--report-only"}:
        raise SystemExit("usage: eval_direct_leaf_search_dev_v2.py [--report-only]")
    state = json.loads(TRACE.read_text(encoding="utf-8")) if report_only else evaluate()
    if report_only:
        verify_saved_state(state)
    else:
        TRACE.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(report(state), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
