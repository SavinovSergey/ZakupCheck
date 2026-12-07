#!/usr/bin/env python3
"""Dev-only diagnosis of exact-law-norm loss after frozen article retrieval.

Detailed case text and retrieved law chunks stay in gitignored data/analysis/.
The tracked report contains aggregates only. Gold labels select articles solely
in the explicitly named oracle control; they never enter a ranking query.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, load_chunks, tokenize  # noqa: E402
from index.chunking_roles import covered_fraction  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, corpus_fingerprint, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from schemas.corpus import Chunk, NormUnit  # noqa: E402

ANALYSIS = ROOT / "data/analysis"
EDITION = ROOT / "data/law/2026-08-04"
EXPECTED_SHA256 = {
    "norm_units": "a24917d32161cd35bbc3c25a36c3b164e0cd09c732f976454cdb6ac6969ee527",
    "chunks": "432247d8cde8e40489793a1f6748a93358c867705b90c3d8390c7e2bfd64a9db",
    "queries": "1c0a70d71a732e0d84e9cb9601d73ca6020ef1a6514dbb0884d6b0ca8d6daf89",
    "article_ranking": "336d38433cf394c5c62b9f1b206bb4231752b55fc413a1b915bdcc8ebbcdee57",
    "combined_cases": "b6fc665e3f41f0b0a24fd42413fc8b7b29e59eb52588acbf657478d5cf1f3d75",
}
STAGE = "verbatim_facet_dense"
ARTICLE_METHOD = "rrf_summary_dense_bm25"
CUTOFFS = (1, 3, 5, 10, 20)
TOKEN_BUDGET = 3000
MAX_CHUNKS = 20
RRF_K = 30
QUERY_SEPARATOR = "\nОспариваемое условие: "


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paired_queries(blind_query: str) -> dict[str, str]:
    """Keep the already clipped complaint argument byte-identical in both arms."""
    if blind_query.count(QUERY_SEPARATOR) != 1:
        raise ValueError("blind query must contain exactly one claim separator")
    argument, claim = blind_query.split(QUERY_SEPARATOR)
    if not argument.startswith("Довод участника: ") or not argument.removeprefix("Довод участника: ").strip() or not claim.strip():
        raise ValueError("incomplete blind argument or claim")
    return {"argument": argument, "argument_claim": blind_query}


def gold_id(row: dict, units: dict[str, NormUnit]) -> str:
    """Use the audited corpus resolution, including projected subpoints."""
    norm_id = row["norm_id"]
    if row["status"] != "found" or norm_id not in units:
        raise ValueError(f"unresolved gold norm: {norm_id}")
    return norm_id


def gold_cohort(gold_units: list[NormUnit]) -> str:
    if not gold_units:
        raise ValueError("case has no gold norms")
    article_count = sum(unit.level == "article" for unit in gold_units)
    if article_count == 0:
        return "all_specific"
    return "article_only" if article_count == len(gold_units) else "mixed_article_gold"


def resolved_gold_units(case: dict, units: dict[str, NormUnit]) -> list[NormUnit]:
    if case["source_cohort"] == "original_verified":
        resolved_ids = [label["norm_id"] for label in case["target"]["gold_norms"]]
        if any(norm_id not in units for norm_id in resolved_ids):
            raise ValueError(f"old gold norm absent from corpus: {case['case_id']}")
    else:
        resolutions = case.get("corpus_audit", {}).get("gold_norm_resolution")
        if not resolutions or len(resolutions) != len(case["target"]["gold_norms"]):
            raise ValueError(f"missing gold resolution: {case['case_id']}")
        resolved_ids = [gold_id(item, units) for item in resolutions]
    gold_units = [units[norm_id] for norm_id in resolved_ids]
    if any(article_key(unit.norm_id) != f"art.{label['article']}"
           for unit, label in zip(gold_units, case["target"]["gold_norms"], strict=True)):
        raise ValueError(f"gold resolution article mismatch: {case['case_id']}")
    return gold_units


def is_match(gold: NormUnit, chunk: Chunk, units: dict[str, NormUnit]) -> bool:
    """A part may be represented by its child point; a point needs its own ID."""
    if gold.norm_id in chunk.norm_ids:
        return True
    if gold.level != "part":
        return False
    for norm_id in chunk.norm_ids:
        parent = units.get(norm_id)
        seen: set[str] = set()
        while parent is not None and parent.parent_norm_id is not None:
            if parent.norm_id in seen:
                raise ValueError(f"cyclic norm hierarchy: {parent.norm_id}")
            seen.add(parent.norm_id)
            if parent.parent_norm_id == gold.norm_id:
                return True
            parent = units.get(parent.parent_norm_id)
    return False


def ranked_indices(scores: np.ndarray, candidate_indices: list[int]) -> list[int]:
    return sorted(candidate_indices, key=lambda i: (-float(scores[i]), i))


def fuse_indices(dense: list[int], bm25: list[int]) -> list[int]:
    if set(dense) != set(bm25):
        raise ValueError("RRF inputs must rank the same candidate chunks")
    scores: dict[int, float] = defaultdict(float)
    for ranking in (dense, bm25):
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1 / (RRF_K + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def budget_pack(ranked: list[Chunk]) -> list[Chunk]:
    """Greedy diagnostic pack; ceil(chars/3) matches the existing retrieval heuristic."""
    packed: list[Chunk] = []
    remaining = TOKEN_BUDGET
    for chunk in ranked[:MAX_CHUNKS]:
        cost = max(1, math.ceil(len(chunk.text) / 3))
        if cost <= remaining:
            packed.append(chunk)
            remaining -= cost
    return packed


def diagnose(
    gold: NormUnit,
    article_rank: int | None,
    all_chunks: list[Chunk],
    ranked: list[Chunk],
    units: dict[str, NormUnit],
    article_cutoff: int = 10,
) -> dict:
    available = any(is_match(gold, chunk, units) for chunk in all_chunks)
    matches = [(rank, chunk) for rank, chunk in enumerate(ranked, 1) if is_match(gold, chunk, units)]
    strict = next((rank for rank, chunk in enumerate(ranked, 1) if gold.norm_id in chunk.norm_ids), None)
    best_rank, best_chunk = matches[0] if matches else (None, None)
    top = {str(k): best_rank is not None and best_rank <= k for k in CUTOFFS}
    pack = budget_pack(ranked)
    budget_hit = any(is_match(gold, chunk, units) for chunk in pack)
    if not available:
        first_loss = "no_structural_chunk"
    elif article_rank is None or article_rank > article_cutoff:
        first_loss = f"article_top{article_cutoff}_miss"
    elif not top[str(MAX_CHUNKS)]:
        first_loss = "chunk_top20_miss"
    elif not budget_hit:
        first_loss = "budget_miss"
    else:
        first_loss = "found"
    span = (gold.char_start, gold.char_end)
    return {
        "available": available,
        "article_rank": article_rank,
        "candidate_chunks": len(ranked),
        "hierarchy_rank": best_rank,
        "strict_id_rank": strict,
        "top_k_hit": top,
        "budget_hit": budget_hit,
        "span_coverage_top20": covered_fraction(ranked[:MAX_CHUNKS], span),
        "span_coverage_budget": covered_fraction(pack, span),
        "matching_chunk_id": best_chunk.chunk_id if best_chunk else None,
        "matching_chunk_text": best_chunk.text if best_chunk else None,
        "first_loss": first_loss,
    }


def load_inputs(args: argparse.Namespace) -> tuple[list[dict], list[dict], dict, list[Chunk], dict[str, NormUnit], dict]:
    paths = {
        "norm_units": args.edition_dir / "norm_units.jsonl",
        "chunks": args.edition_dir / "chunks_structural_m700.jsonl",
        "queries": args.queries,
        "article_ranking": args.article_ranking,
        "combined_cases": args.combined_cases,
    }
    actual = {name: sha256(path) for name, path in paths.items()}
    if actual != EXPECTED_SHA256:
        raise ValueError(f"frozen input hashes differ: {actual}")
    queries = sorted((row for row in read_jsonl(args.queries) if row["split"] == "dev"), key=lambda row: row["case_id"])
    cases = {row["case_id"]: row for row in read_jsonl(args.combined_cases) if row["split"] == "dev"}
    trace = json.loads(args.article_ranking.read_text(encoding="utf-8"))
    chunks = load_chunks(paths["chunks"])
    units_list = [NormUnit.model_validate(row) for row in read_jsonl(paths["norm_units"])]
    units = {unit.norm_id: unit for unit in units_list}
    if len(queries) != 139 or len(cases) != 139 or len(units) != len(units_list) or len(chunks) != 2102:
        raise ValueError("dev cases, unique norm units or m700 chunks changed")
    query_ids = [row["case_id"] for row in queries]
    trace_ids = {key.removesuffix(":blind") for key in trace["rankings"] if key.endswith(":blind")}
    if len(query_ids) != len(set(query_ids)) or set(query_ids) != set(cases) or set(query_ids) != trace_ids:
        raise ValueError("139 dev case IDs do not match combined cases and article ranking")
    article_hits = []
    article_recalls = []
    for row in queries:
        case = cases[row["case_id"]]
        if case["case_group_id"] != row["case_group_id"] or case["target"]["gold_articles"] != row["gold_articles"]:
            raise ValueError(f"query/combined case mismatch: {row['case_id']}")
        ranking = trace["rankings"][row["case_id"] + ":blind"][STAGE][ARTICLE_METHOD]
        if len(ranking) != len(set(ranking)) or len(ranking) < 10:
            raise ValueError(f"invalid article ranking: {row['case_id']}")
        gold_articles = {f"art.{value}" for value in row["gold_articles"]}
        found = gold_articles & set(ranking[:10])
        article_hits.append(bool(found))
        article_recalls.append(len(found) / len(gold_articles))
    if sum(article_hits) != 132 or abs(statistics.mean(article_recalls) - 0.9100719424460432) > 1e-12:
        raise ValueError("frozen article top-10 metrics do not reproduce 132/139, 0.9100719424")
    meta = {
        "schema_version": 1,
        "split": "dev",
        "input_sha256": actual,
        "chunk_fingerprint": corpus_fingerprint(chunks),
        "article_stage": STAGE,
        "article_method": ARTICLE_METHOD,
        "article_hit_at_10": sum(article_hits),
        "article_recall_at_10": statistics.mean(article_recalls),
        "model": DENSE_MODEL,
        "query_prefix": DENSE_QUERY_PREFIX,
        "document_prefix": "",
        "rrf_k": RRF_K,
        "budget_tokens": TOKEN_BUDGET,
        "budget_max_chunks": MAX_CHUNKS,
        "token_cost": "ceil(len(chunk.text)/3)",
    }
    return queries, list(cases.values()), trace, chunks, units, meta


def evaluate(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    queries, cases, article_trace, chunks, units, meta = load_inputs(args)
    cases_by_id = {row["case_id"]: row for row in cases}
    chunk_articles = [{article_key(norm_id) for norm_id in chunk.norm_ids} for chunk in chunks]
    by_article: dict[str, list[int]] = defaultdict(list)
    for index, articles in enumerate(chunk_articles):
        for article in articles:
            by_article[article].append(index)
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.build(chunks, encoder, cache_dir=args.cache_dir, model_name=DENSE_MODEL, max_chunk=700)
    bm25 = Bm25Index(chunks)
    paired = {row["case_id"]: paired_queries(row["blind_query"]) for row in queries}
    query_items = [(row["case_id"], variant, paired[row["case_id"]][variant])
                   for row in queries for variant in ("argument", "argument_claim")]
    query_vectors = normalize(encoder.encode([item[2] for item in query_items], prefix=DENSE_QUERY_PREFIX))
    meta["dense_cache_dir"] = str(args.cache_dir)
    meta["dense_truncated_chunks"] = dense.truncated
    meta["cases"] = len(queries)
    rows: list[dict] = []
    excluded: list[dict] = []
    for (case_id, variant, query), vector in zip(query_items, query_vectors, strict=True):
        case = cases_by_id[case_id]
        ranking = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
        gold_units = resolved_gold_units(case, units)
        cohort = gold_cohort(gold_units)
        if variant == "argument":
            for unit in gold_units:
                if unit.level == "article":
                    excluded.append({"case_id": case_id, "case_group_id": case["case_group_id"],
                                     "gold_norm_id": unit.norm_id, "article_rank": ranking.index(article_key(unit.norm_id)) + 1})
        bm25_scores = bm25._bm25.get_scores(tokenize(query))
        dense_scores = dense._vectors @ vector
        for article_source, articles in (("predicted_top10", ranking[:10]),
                                         ("oracle_gold", sorted({article_key(unit.norm_id) for unit in gold_units}))):
            indices = sorted({index for article in articles for index in by_article.get(article, [])})
            bm25_rank = ranked_indices(bm25_scores, indices)
            dense_rank = ranked_indices(dense_scores, indices)
            rankings = {"bm25": bm25_rank, "dense": dense_rank, "rrf": fuse_indices(dense_rank, bm25_rank)}
            for method, ordered in rankings.items():
                ranked_chunks = [chunks[index] for index in ordered]
                for unit in gold_units:
                    if unit.level == "article":
                        continue
                    article = article_key(unit.norm_id)
                    predicted_rank = ranking.index(article) + 1 if article in ranking else None
                    article_rank = predicted_rank if article_source == "predicted_top10" else articles.index(article) + 1
                    matching_pool = [chunks[index] for index in by_article.get(article, [])]
                    diagnostic = diagnose(unit, article_rank, matching_pool, ranked_chunks, units)
                    rows.append({
                        "case_id": case_id, "case_group_id": case["case_group_id"],
                        "cohort": cohort,
                        "gold_norm_id": unit.norm_id, "gold_level": unit.level,
                        "gold_article": article, "query_variant": variant,
                        "article_source": article_source, "method": method,
                        "predicted_article_rank": predicted_rank,
                        **diagnostic,
                    })
    meta["all_specific_cases"] = len({row["case_id"] for row in rows if row["cohort"] == "all_specific"})
    meta["mixed_article_cases"] = len({row["case_id"] for row in rows if row["cohort"] == "mixed_article_gold"})
    meta["excluded_article_gold"] = excluded
    if meta["all_specific_cases"] != 130 or meta["mixed_article_cases"] != 4 or len(excluded) != 9:
        raise ValueError("exact-gold cohort changed; inspect article-level labels")
    return meta, rows


def aggregate(rows: list[dict], *, source: str, variant: str, method: str) -> dict:
    selected = [row for row in rows if row["cohort"] == "all_specific" and row["article_source"] == source
                and row["query_variant"] == variant and row["method"] == method]
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        by_case[row["case_id"]].append(row)
    if len(by_case) != 130:
        raise ValueError("expected 130 fully specific dev cases")
    result = {"labels": len(selected), "cases": len(by_case), "cutoffs": {},
              "losses": dict(sorted(Counter(row["first_loss"] for row in selected).items()))}
    for k in CUTOFFS:
        key = str(k)
        result["cutoffs"][key] = {
            "label_hit": sum(row["top_k_hit"][key] for row in selected),
            "case_all_hit": sum(all(row["top_k_hit"][key] for row in group) for group in by_case.values()),
            "strict_label_hit": sum(row["strict_id_rank"] is not None and row["strict_id_rank"] <= k for row in selected),
            "mean_span_coverage": statistics.mean(row["span_coverage_top20"] for row in selected) if k == 20 else None,
        }
    result["budget"] = {
        "label_hit": sum(row["budget_hit"] for row in selected),
        "case_all_hit": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
        "mean_span_coverage": statistics.mean(row["span_coverage_budget"] for row in selected),
    }
    return result


def render_report(meta: dict, rows: list[dict]) -> str:
    primary = {source: {variant: {method: aggregate(rows, source=source, variant=variant, method=method)
                                  for method in ("bm25", "dense", "rrf")}
                        for variant in ("argument", "argument_claim")}
               for source in ("predicted_top10", "oracle_gold")}
    chosen = primary["predicted_top10"]["argument_claim"]["rrf"]
    n = chosen["labels"]
    groups = sorted({row["case_id"]: row["case_group_id"] for row in rows if row["cohort"] == "all_specific"}.items())
    case_ids = [case_id for case_id, _ in groups]
    case_groups = [group for _, group in groups]
    def case_recall(variant: str) -> list[float]:
        lookup: dict[str, list[bool]] = defaultdict(list)
        for row in rows:
            if row["cohort"] == "all_specific" and row["article_source"] == "predicted_top10" and row["method"] == "rrf" and row["query_variant"] == variant:
                lookup[row["case_id"]].append(row["budget_hit"])
        return [statistics.mean(lookup[case_id]) for case_id in case_ids]
    ci = paired_group_bootstrap(case_recall("argument"), case_recall("argument_claim"), case_groups,
                                samples=5000, seed=20261008)
    lines = ["# Где теряется точная норма · dev", "",
             "> Историческая оценка v1 до проверки связи gold-норм с выбранным доводом. "
             "Исправленная разметка и пересчёт приведены в "
             "[отчёте dev v2](exact_norm_funnel_dev_gold_v2.md). Цифры ниже сохранены для "
             "воспроизводимости прежних экспериментов.", "",
             "Диагностический поиск по структурным чанкам `m700` после зафиксированного рейтинга статей. "
             "139 dev-кейсов; основная метрика: 130 кейсов со всеми gold-нормами на уровне части/пункта "
             f"({n} gold-вхождений). Holdout не использован. Существующий pipeline и генератор не менялись.", "",
             f"Статьи: `{STAGE}` / `{ARTICLE_METHOD}`; Hit@10 {meta['article_hit_at_10']}/139, "
             f"Recall@10 {meta['article_recall_at_10']:.3f}. Поиск чанков: BM25, dense и RRF k={RRF_K}, веса 1:1. "
             "RRF ранжирует все чанки выбранных статей; параметры не подбирались по gold. "
             "Рейтинг статей получен по `argument_claim` и одинаков для обоих вариантов запроса к чанкам.", "",
             "| Источник статей | Запрос | Метод | Норма @1 | @3 | @5 | @10 | @20 | Все нормы @20 | Бюджет: нормы | Бюджет: кейсы |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for source in ("predicted_top10", "oracle_gold"):
        for variant in ("argument", "argument_claim"):
            for method in ("bm25", "dense", "rrf"):
                item = primary[source][variant][method]
                c = item["cutoffs"]
                lines.append(f"| `{source}` | `{variant}` | `{method}` | " + " | ".join(
                    f"{c[str(k)]['label_hit']}/{n}" for k in CUTOFFS) +
                    f" | {c['20']['case_all_hit']}/130 | {item['budget']['label_hit']}/{n} | "
                    f"{item['budget']['case_all_hit']}/130 |")
    lines += ["", "Кейсы со всеми нормами для `predicted_top10` + `argument_claim` + `rrf`: " +
              ", ".join(f"@{k} {chosen['cutoffs'][str(k)]['case_all_hit']}/130" for k in CUTOFFS) +
              f"; после бюджета {chosen['budget']['case_all_hit']}/130."]
    lines += ["", "## Первая причина потери", "",
              "Для основного варианта `predicted_top10` + `argument_claim` + `rrf`, "
              "по каждому gold-вхождению после бюджета 20 чанков / 3000 токенов:", "",
              "| Причина | Вхождений |", "|---|---:|"]
    labels = (("no_structural_chunk", "Нет чанка с ID нормы или дочернего пункта"),
              ("article_top10_miss", "Gold-статья вне top-10"),
              ("chunk_top20_miss", "Чанк ниже top-20"),
              ("budget_miss", "Чанк в top-20, но вне бюджета"),
              ("found", "Норма в бюджете"))
    for key, label in labels:
        lines.append(f"| {label} | {chosen['losses'].get(key, 0)} |")
    selected_pairs = {
        (row["case_id"], row["gold_norm_id"], row["article_source"]): row
        for row in rows if row["cohort"] == "all_specific"
        and row["query_variant"] == "argument_claim" and row["method"] == "rrf"
    }
    rank_misses = [row for key, row in selected_pairs.items()
                   if key[2] == "predicted_top10" and row["first_loss"] == "chunk_top20_miss"]
    recovered_by_oracle = sum(selected_pairs[(row["case_id"], row["gold_norm_id"], "oracle_gold")]
                              ["top_k_hit"]["20"] for row in rank_misses)
    lines += ["", f"Из {len(rank_misses)} потерь на ранжировании чанков {recovered_by_oracle} "
              "восстанавливаются в top-20 при замене списка кандидатов на gold-статьи; "
              f"оставшиеся {len(rank_misses) - recovered_by_oracle} не попадают в top-20 "
              "даже внутри gold-статей. Это указывает на существенную конкуренцию с чанками "
              "лишних статей; gold-фильтр применяется только в диагностике."]
    mixed_ids = {row["case_id"] for row in rows if row["cohort"] == "mixed_article_gold"}
    excluded = sorted(meta["excluded_article_gold"], key=lambda item: (item["case_id"], item["gold_norm_id"]))
    lines += ["", "## Кейсы с gold только на уровне статьи", "",
              "Эти девять кейсов не входят в основную метрику точной нормы. "
              "Метки ниже обезличены; соответствие исходным ID хранится в локальных метаданных.", "",
              "| Кейс | Тип | Gold-статья | Ранг статьи |",
              "|---|---|---|---:|"]
    for index, item in enumerate(excluded, 1):
        kind = "смешанный" if item["case_id"] in mixed_ids else "только статья"
        rank = item["article_rank"]
        lines.append(f"| A{index:02d} | {kind} | `{article_key(item['gold_norm_id'])}` | "
                     f"{rank if rank <= 10 else f'{rank} (вне top-10)'} |")
    lines += ["", "## Контроль точности и границы интерпретации", "",
              f"Для того же варианта и RRF: иерархическое попадание @20 {chosen['cutoffs']['20']['label_hit']}/{n}; "
              f"строгое совпадение ID {chosen['cutoffs']['20']['strict_label_hit']}/{n}. "
              f"Среднее покрытие исходного фрагмента: top-20 {chosen['cutoffs']['20']['mean_span_coverage']:.3f}, "
              f"бюджет {chosen['budget']['mean_span_coverage']:.3f}. "
              "Совпадение дочернего пункта с gold-частью считается попаданием, но не гарантирует, "
              "что весь текст части помещён в контекст.", "",
              f"Вклад claim в среднюю долю найденных норм на кейс в бюджете (`rrf`, predicted): "
              f"{ci.mean_delta:+.3f}, парный bootstrap по группам, 95% CI [{ci.low:+.3f}, {ci.high:+.3f}]. "
              "Аргумент в обеих версиях запроса совпадает побайтно.", "",
              f"Исключены из метрики точной нормы {len(meta['excluded_article_gold'])} article-level gold-вхождений "
              f"в {meta['mixed_article_cases']} смешанных и "
              f"{139 - meta['all_specific_cases'] - meta['mixed_article_cases']} article-only кейсах. "
              "Они остаются в проверке article Hit/Recall. Частные результаты по смешанным кейсам есть в локальном trace.", "",
              "`oracle_gold` — диагностический контроль с фильтром по gold-статьям: он одновременно "
              "возвращает пропущенные статьи и убирает лишние, поэтому разница с `predicted_top10` "
              "не равна только числу пропущенных статей. Gold не передаётся в запрос или оценку чанков. "
              "Бюджет — простой жадный диагностический pack, "
              "не production evidence pack. Чанки ранжируются внутри выбранных статей без CE.", "",
              "## Воспроизведение", "",
              "```bash", ".venv/bin/python scripts/eval_exact_norm_funnel.py", "```", "",
              "Подробная таблица с кейсами и текстом чанков: gitignored "
              "`data/analysis/exact_norm_funnel_dev.jsonl`; метаданные: "
              "`data/analysis/exact_norm_funnel_dev.meta.json`. Повторная сборка отчёта без модели: "
              "`--report-only`.", "",
              "SHA-256 входов:", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- fingerprint чанков dense: `{meta['chunk_fingerprint']}`", "",
              f"Модель `{meta['model']}`; query prefix `{meta['query_prefix']}`; document prefix пустой; "
              f"усечённых чанков при 512 токенах: {meta['dense_truncated_chunks']}.", ""]
    lines += ["Следующий эксперимент: проверить отбор статей и квоту чанков на статью "
              "при том же зафиксированном dev-наборе; затем разбирать 31 случай, "
              "который остаётся ниже top-20 даже после gold-фильтра. "
              "Это направление для проверки, а не оценка качества нового метода.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--combined-cases", type=Path, default=ANALYSIS / "simple_scenario_combined.jsonl")
    parser.add_argument("--article-ranking", type=Path, default=ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--cache-dir", type=Path, default=ANALYSIS / "dense_exact_norm_m700")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "exact_norm_funnel_dev.jsonl")
    parser.add_argument("--meta", type=Path, default=ANALYSIS / "exact_norm_funnel_dev.meta.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/exact_norm_funnel_dev.md")
    parser.add_argument("--report-only", action="store_true", help="Rebuild aggregate report from existing local trace")
    args = parser.parse_args()
    analysis_dir = ANALYSIS.resolve()
    if not args.out.resolve().is_relative_to(analysis_dir) or not args.meta.resolve().is_relative_to(analysis_dir):
        raise ValueError("detailed case results must stay under gitignored data/analysis")
    if args.report_only:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        if meta.get("trace_sha256") != sha256(args.out):
            raise ValueError("detailed trace differs from evaluation metadata")
        rows = read_jsonl(args.out)
        actual = {"norm_units": sha256(args.edition_dir / "norm_units.jsonl"),
                  "chunks": sha256(args.edition_dir / "chunks_structural_m700.jsonl"),
                  "queries": sha256(args.queries), "article_ranking": sha256(args.article_ranking),
                  "combined_cases": sha256(args.combined_cases)}
        if meta["input_sha256"] != actual or actual != EXPECTED_SHA256:
            raise ValueError("report inputs differ from frozen evaluation")
    else:
        meta, rows = evaluate(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        meta["trace_sha256"] = sha256(args.out)
        args.meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(meta, rows), encoding="utf-8")
    print(f"wrote {args.report}; {len(rows)} detailed rows in {args.out}")


if __name__ == "__main__":
    main()
