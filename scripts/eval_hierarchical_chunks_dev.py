#!/usr/bin/env python3
"""Dev-only article -> part -> chunk retrieval without a cross-encoder.

The article top-10, m700 corpus and diagnostic context budget are frozen.
Gold labels are used only after ranking. Detailed traces stay in data/analysis/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.chunking_roles import covered_fraction  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from schemas.corpus import Chunk, NormUnit  # noqa: E402
from scripts.eval_exact_norm_funnel import (  # noqa: E402
    ANALYSIS, ARTICLE_METHOD, EDITION, STAGE, budget_pack, diagnose,
    fuse_indices, gold_cohort, is_match, load_inputs, paired_queries,
    ranked_indices, read_jsonl, resolved_gold_units, sha256,
)

PARENT_CAPS = (3, 5, 10)
VARIANTS = ("argument", "argument_claim")
TRACE = ANALYSIS / "hierarchical_chunks_dev.json"
REPORT = ROOT / "evals/reports/hierarchical_chunks_dev.md"


def parent_id(chunk: Chunk, units: dict[str, NormUnit]) -> str:
    """Map a structural chunk to its one enclosing part, or bare article."""
    parents = set()
    for norm_id in chunk.norm_ids:
        unit = units[norm_id]
        while unit.level == "point":
            if unit.parent_norm_id is None:
                raise ValueError(f"point without part: {unit.norm_id}")
            unit = units[unit.parent_norm_id]
        parents.add(unit.norm_id)
    if len(parents) != 1:
        raise ValueError(f"chunk crosses parent parts: {chunk.chunk_id}")
    return parents.pop()


def part_id(gold: NormUnit, units: dict[str, NormUnit]) -> str:
    if gold.level == "point":
        if gold.parent_norm_id is None or units[gold.parent_norm_id].level != "part":
            raise ValueError(f"point without part: {gold.norm_id}")
        return gold.parent_norm_id
    return gold.norm_id


def hierarchical_order(
    dense_rank: list[int], bm25_rank: list[int], chunk_parents: list[str],
    *, parent_cap: int, parent_order: list[str] | None = None,
) -> tuple[list[int], list[str]]:
    """RRF route to parts, then diagonal traversal of local RRF child ranks.

    A parent is represented by its best descendant rank in each modality.
    The diagonal traversal gives both additional parts and deeper siblings a
    chance in the common context budget. It uses no gold labels or CE model.
    """
    if parent_cap <= 0 or set(dense_rank) != set(bm25_rank):
        raise ValueError("invalid parent cap or modality candidate sets")
    by_parent: dict[str, list[int]] = defaultdict(list)
    for index in dense_rank:
        by_parent[chunk_parents[index]].append(index)
    dense_pos = {index: rank for rank, index in enumerate(dense_rank, 1)}
    bm25_pos = {index: rank for rank, index in enumerate(bm25_rank, 1)}
    best_dense = {parent: min(dense_pos[index] for index in indices)
                  for parent, indices in by_parent.items()}
    best_bm25 = {parent: min(bm25_pos[index] for index in indices)
                  for parent, indices in by_parent.items()}
    if parent_order is None:
        dense_parents = sorted(by_parent, key=lambda parent: (best_dense[parent], parent))
        bm25_parents = sorted(by_parent, key=lambda parent: (best_bm25[parent], parent))
        parent_scores: dict[str, float] = defaultdict(float)
        for order in (dense_parents, bm25_parents):
            for rank, parent in enumerate(order, 1):
                parent_scores[parent] += 1 / (30 + rank)
        parents = sorted(by_parent, key=lambda parent: (-parent_scores[parent], parent))
    else:
        if len(parent_order) != len(by_parent) or set(parent_order) != set(by_parent):
            raise ValueError("parent order must cover exactly the candidate parts")
        parents = parent_order
    chosen = parents[:parent_cap]
    child_ranks: list[tuple[int, int, int]] = []
    for parent_rank, parent in enumerate(chosen, 1):
        indices = by_parent[parent]
        local_dense = sorted(indices, key=dense_pos.__getitem__)
        local_bm25 = sorted(indices, key=bm25_pos.__getitem__)
        for child_rank, index in enumerate(fuse_indices(local_dense, local_bm25), 1):
            child_ranks.append((parent_rank + child_rank, parent_rank, index))
    child_ranks.sort()
    return [index for _, _, index in child_ranks], parents


def fulltext_parent_order(
    bm25_scores: np.ndarray, dense_scores: np.ndarray,
    candidate_parents: set[str], parent_index: dict[str, int],
) -> list[str]:
    """Fuse ranks from full part text BM25 and pooled descendant vectors."""
    candidates = sorted(candidate_parents)
    dense = sorted(candidates, key=lambda p: (-float(dense_scores[parent_index[p]]), p))
    bm25 = sorted(candidates, key=lambda p: (-float(bm25_scores[parent_index[p]]), p))
    scores: dict[str, float] = defaultdict(float)
    for ranking in (dense, bm25):
        for rank, parent in enumerate(ranking, 1):
            scores[parent] += 1 / (30 + rank)
    return sorted(candidates, key=lambda p: (-scores[p], p))


def prior_baseline(path: Path) -> dict[tuple[str, str, str], dict]:
    rows = [row for row in read_jsonl(path)
            if row["cohort"] == "all_specific"
            and row["article_source"] == "predicted_top10" and row["method"] == "rrf"]
    result = {(row["case_id"], row["gold_norm_id"], row["query_variant"]): row for row in rows}
    if len(rows) != len(result) or len(result) != 173 * 2:
        raise ValueError("incomplete frozen RRF baseline")
    return result


def evaluate(args: argparse.Namespace) -> dict:
    queries, cases, article_trace, chunks, units, meta = load_inputs(args)
    cases_by_id = {row["case_id"]: row for row in cases}
    prior = prior_baseline(args.prior_trace)
    chunk_parents = [parent_id(chunk, units) for chunk in chunks]
    by_article: dict[str, list[int]] = defaultdict(list)
    for index, chunk in enumerate(chunks):
        by_article[article_key(chunk.norm_ids[0])].append(index)
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=args.cache_dir,
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("corrected m700 dense cache missing")
    query_items = [(row["case_id"], variant, paired_queries(row["blind_query"])[variant])
                   for row in queries for variant in VARIANTS]
    query_vectors = normalize(encoder.encode([item[2] for item in query_items], prefix=DENSE_QUERY_PREFIX))
    bm25 = Bm25Index(chunks)
    all_parents = sorted(set(chunk_parents), key=lambda p: units[p].order)
    parent_index = {parent: index for index, parent in enumerate(all_parents)}
    parent_bm25 = BM25Okapi([tokenize(units[parent].text) or ["_empty"] for parent in all_parents])
    child_indices: dict[str, list[int]] = defaultdict(list)
    for index, parent in enumerate(chunk_parents):
        child_indices[parent].append(index)
    parent_vectors = normalize(np.stack([
        dense._vectors[child_indices[parent]].mean(axis=0) for parent in all_parents
    ]))
    rows: list[dict] = []
    for (case_id, variant, query), vector in zip(query_items, query_vectors, strict=True):
        case = cases_by_id[case_id]
        golds = resolved_gold_units(case, units)
        if gold_cohort(golds) != "all_specific":
            continue
        article_order = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
        articles = article_order[:10]
        candidates = sorted(index for article in articles for index in by_article.get(article, []))
        bm25_rank = ranked_indices(bm25._bm25.get_scores(tokenize(query)), candidates)
        dense_rank = ranked_indices(dense._vectors @ vector, candidates)
        baseline = fuse_indices(dense_rank, bm25_rank)
        rankings: dict[str, tuple[list[int], list[str]]] = {"flat_rrf": (baseline, [])}
        candidate_parents = {chunk_parents[index] for index in candidates}
        text_parents = fulltext_parent_order(
            parent_bm25.get_scores(tokenize(query)), parent_vectors @ vector,
            candidate_parents, parent_index)
        for cap in PARENT_CAPS:
            rankings[f"child_max_{cap}"] = hierarchical_order(
                dense_rank, bm25_rank, chunk_parents, parent_cap=cap)
            rankings[f"part_text_{cap}"] = hierarchical_order(
                dense_rank, bm25_rank, chunk_parents, parent_cap=cap,
                parent_order=text_parents)
        parent_ranks = {
            "child_max": {p: rank for rank, p in enumerate(rankings[f"child_max_{PARENT_CAPS[0]}"][1], 1)},
            "part_text": {p: rank for rank, p in enumerate(text_parents, 1)},
        }
        for method, (order, _) in rankings.items():
            ranked = [chunks[index] for index in order]
            packed = budget_pack(ranked)
            packed_ids = [chunk.chunk_id for chunk in packed]
            for gold in golds:
                article = article_key(gold.norm_id)
                article_rank = article_order.index(article) + 1
                detail = diagnose(gold, article_rank,
                                  [chunks[index] for index in by_article.get(article, [])],
                                  ranked, units)
                row = {
                    "case_id": case_id, "case_group_id": case["case_group_id"],
                    "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                    "variant": variant, "method": method,
                    "gold_part_rank": parent_ranks[method.rsplit("_", 1)[0]].get(part_id(gold, units))
                    if method != "flat_rrf" else None,
                    "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                    "selected_chunk_ids": [chunk.chunk_id for chunk in ranked[:20]],
                    "budget_chunk_ids": packed_ids,
                    "packed_tokens": sum(max(1, math.ceil(len(chunk.text) / 3)) for chunk in packed),
                    "span_coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                    **detail,
                }
                rows.append(row)
                if method == "flat_rrf":
                    ref = prior[(case_id, gold.norm_id, variant)]
                    if (row["top_k_hit"] != ref["top_k_hit"] or row["budget_hit"] != ref["budget_hit"]
                            or row["first_loss"] != ref["first_loss"]):
                        raise ValueError(f"flat baseline differs: {case_id}/{gold.norm_id}/{variant}")
    expected = 173 * len(VARIANTS) * (1 + 2 * len(PARENT_CAPS))
    if len(rows) != expected:
        raise ValueError(f"incomplete evaluation: {len(rows)} != {expected}")
    return {"meta": {**meta, "prior_trace_sha256": sha256(args.prior_trace),
                      "parent_caps": list(PARENT_CAPS), "query_variants": list(VARIANTS),
                      "dense_truncated_chunks": dense.truncated,
                      "algorithm": "Parent: child-max rank RRF or full-text BM25 + mean descendant dense RRF; "
                                   "local RRF for children; diagonal parent+child rank traversal"},
            "rows": rows}


def summary(rows: list[dict]) -> dict:
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    if len(rows) != 173 or len(by_case) != 130:
        raise ValueError("primary cohort changed")
    return {
        "top20": sum(row["top_k_hit"]["20"] for row in rows),
        "budget": sum(row["budget_hit"] for row in rows),
        "strict": sum(row["strict_budget_hit"] for row in rows),
        "cases_all": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
        "coverage": statistics.mean(row["span_coverage_budget"] for row in rows),
        "mean_chunks": statistics.mean(len(group[0]["budget_chunk_ids"]) for group in by_case.values()),
        "mean_tokens": statistics.mean(group[0]["packed_tokens"] for group in by_case.values()),
        "losses": dict(sorted(Counter(row["first_loss"] for row in rows).items())),
    }


def render_report(state: dict) -> str:
    rows = state["rows"]
    methods = ("flat_rrf", *(f"child_max_{cap}" for cap in PARENT_CAPS),
               *(f"part_text_{cap}" for cap in PARENT_CAPS))
    groups = {(variant, method): [row for row in rows if row["variant"] == variant and row["method"] == method]
              for variant in VARIANTS for method in methods}
    metrics = {key: summary(value) for key, value in groups.items()}
    baseline = {(row["case_id"], row["gold_norm_id"]): row
                for row in groups[("argument_claim", "flat_rrf")]}
    lines = ["# Иерархический поиск точной нормы · dev", "",
             "Исследовательский поиск без cross-encoder по фиксированным top-10 статьям. "
             "Корпус m700 и рейтинг статей не меняются: 139 dev-кейсов, основная метрика "
             "по 130 полностью размеченным кейсам / 173 нормам. Gold не используется при поиске. "
             "Holdout и рабочий pipeline не затронуты.", "",
             "Сравниваются два способа ранжировать части: `child_max` объединяет "
             "лучшие ранги дочернего чанка в dense и BM25; `part_text` объединяет "
             "BM25 по полному тексту части и dense по среднему вектору её чанков. "
             "Оба используют равновесный RRF (k=30). Внутри части её чанки "
             "ранжируются локальным RRF. Выдача идёт по диагонали: сначала небольшая "
             "глубина у лучших частей, затем более глубокие чанки этих же частей. "
             "Число допустимых частей ограничено 3/5/10; это проверка чувствительности, "
             "а не подбор на holdout. Бюджет прежний: первые 20 чанков, до 3000 "
             "условных токенов `ceil(chars/3)`.", "",
             "## Попадание нормы после общего бюджета", "",
             "| Запрос | Маршрут | Норм @20 | Норм в бюджете | Все нормы в кейсе | Строгий ID | Покрытие gold-текста | Чанков / токенов |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        for method in methods:
            item = metrics[(variant, method)]
            lines.append(f"| `{variant}` | `{method}` | {item['top20']}/173 | {item['budget']}/173 | "
                         f"{item['cases_all']}/130 | {item['strict']}/173 | {item['coverage']:.3f} | "
                         f"{item['mean_chunks']:.1f} / {item['mean_tokens']:.0f} |")
    lines += ["", "## Разница между частями и пунктами", "",
              "Итоговая метрика скрывает обмен: маршрут чаще выводит точный пункт, "
              "но реже сохраняет текст части. Покрытие — доля gold-фрагмента "
              "в отобранном контексте; для части оно считается по всему её тексту.", "",
              "| Маршрут, `argument_claim` | Уровень | Норм в бюджете | Строгий ID | Среднее покрытие | Покрытие ≥50% |",
              "|---|---|---:|---:|---:|---:|"]
    for method in ("flat_rrf", f"child_max_{PARENT_CAPS[-1]}", f"part_text_{PARENT_CAPS[-1]}"):
        for level in ("part", "point"):
            sample = [row for row in groups[("argument_claim", method)] if row["gold_level"] == level]
            lines.append(f"| `{method}` | `{level}` | {sum(row['budget_hit'] for row in sample)}/{len(sample)} | "
                         f"{sum(row['strict_budget_hit'] for row in sample)}/{len(sample)} | "
                         f"{statistics.mean(row['span_coverage_budget'] for row in sample):.3f} | "
                         f"{sum(row['span_coverage_budget'] >= 0.5 for row in sample)}/{len(sample)} |")
    lines += ["", "## Парная проверка `argument_claim`", "",
              "Сравнение с плоским RRF на тех же нормах. Интервал — bootstrap по группам "
              "кейсов для разницы средней доли найденных норм на кейс; это dev, "
              "не внешняя оценка нового метода.", "",
              "| Маршрут | Вернулось / потерялось | Разница по кейсам, 95% ДИ | Потери: статьи / выбор частей / чанки / бюджет |",
              "|---|---:|---:|---:|"]
    base_cases: dict[str, list[dict]] = defaultdict(list)
    for row in baseline.values():
        base_cases[row["case_id"]].append(row)
    case_ids = sorted(base_cases)
    group_ids = [base_cases[case_id][0]["case_group_id"] for case_id in case_ids]
    base_values = [statistics.mean(row["budget_hit"] for row in base_cases[case_id]) for case_id in case_ids]
    for method in methods[1:]:
        cap = int(method.rsplit("_", 1)[1])
        sample = groups[("argument_claim", method)]
        by_case: dict[str, list[dict]] = defaultdict(list)
        for row in sample:
            by_case[row["case_id"]].append(row)
        values = [statistics.mean(row["budget_hit"] for row in by_case[case_id]) for case_id in case_ids]
        ci = paired_group_bootstrap(base_values, values, group_ids, samples=5000, seed=20261201)
        rescued = sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample)
        harmed = sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample)
        losses = metrics[("argument_claim", method)]["losses"]
        parent_miss = sum(row["article_rank"] <= 10 and
                          (row["gold_part_rank"] is None or row["gold_part_rank"] > cap) for row in sample)
        lines.append(f"| `{method}` | +{rescued} / -{harmed} | "
                     f"{ci.mean_delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}] | "
                     f"{losses.get('article_top10_miss', 0)} / {parent_miss} / "
                     f"{losses.get('chunk_top20_miss', 0) - parent_miss} / {losses.get('budget_miss', 0)} |")
    found_article = [row for row in groups[("argument_claim", f"part_text_{PARENT_CAPS[0]}")]
                     if row["article_rank"] <= 10]
    lines += ["", "## Потолок маршрутизации по частям", "",
              f"При найденной статье в top-10: {len(found_article)}/173 норм. "
              "Сколько gold-частей доступно в shortlist по их рангу (одна часть "
              "может отвечать нескольким нормам):", "",
              "| Способ | Частей | Норм в gold-части |", "|---|---:|---:|"]
    for route in ("child_max", "part_text"):
        route_rows = [row for row in groups[("argument_claim", f"{route}_{PARENT_CAPS[0]}")]
                      if row["article_rank"] <= 10]
        for cap in PARENT_CAPS:
            lines.append(f"| `{route}` | {cap} | {sum(row['gold_part_rank'] is not None and row['gold_part_rank'] <= cap for row in route_rows)}/{len(route_rows)} |")
    lines += ["", "Иерархическое попадание части допускает дочерний пункт; "
              "строгий ID и покрытие полного текста gold-нормы приведены отдельно. "
              "Для частей с длинным перечислением один найденный пункт может дать "
              "минимальное покрытие всей части. Эта оценка измеряет retrieval, "
              "а не юридическую достаточность цитаты.", "",
              "## Вывод", "",
              "Оба проверенных иерархических маршрута уступают плоскому RRF по "
              "попаданию всех gold-норм в бюджет. Углубление в лучшие части "
              "возвращает часть точных пунктов, но вытесняет нормы уровня части, "
              "особенно когда часть имеет более низкий ранг. `part_text` не "
              "устраняет проблему выбора части. Эти правила не следует "
              "подключать к рабочему pipeline. Следующий предмет работы — "
              "сделать представление длинной части и её дочерних пунктов "
              "достаточно различимым для маршрутизации, затем повторить "
              "оценку полноты цитаты при том же бюджете.", "",
              "## Воспроизведение", "",
              "```bash", ".venv/bin/python scripts/eval_hierarchical_chunks_dev.py",
              ".venv/bin/python scripts/eval_hierarchical_chunks_dev.py --report-only", "```", "",
              "Детальные покейсовые результаты и выбранные ID чанков: "
              "gitignored `data/analysis/hierarchical_chunks_dev.json`.", "",
              "SHA-256 входов:", ""]
    for name, digest in state["meta"]["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- `prior_trace`: `{state['meta']['prior_trace_sha256']}`",
              f"- `dense_truncated_chunks`: {state['meta']['dense_truncated_chunks']}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--combined-cases", type=Path, default=ANALYSIS / "simple_scenario_combined.jsonl")
    parser.add_argument("--article-ranking", type=Path, default=ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--cache-dir", type=Path, default=ANALYSIS / "dense_exact_norm_m700")
    parser.add_argument("--prior-trace", type=Path, default=ANALYSIS / "exact_norm_funnel_dev.jsonl")
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    state = json.loads(args.trace.read_text(encoding="utf-8")) if args.report_only else evaluate(args)
    if not args.report_only:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(state), encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()
