#!/usr/bin/env python3
"""Compare structural evidence chunk sizes on the frozen 139-case dev cohort.

Article top-10, queries, model, scoring and 20-chunk/3000-token diagnostic
budget are fixed. Gold labels only evaluate ranked evidence. Detailed traces
stay in gitignored data/analysis/; no working retrieval is changed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, load_chunks, tokenize  # noqa: E402
from index.chunking_roles import covered_fraction  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, corpus_fingerprint, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_exact_norm_funnel import (  # noqa: E402
    ANALYSIS, ARTICLE_METHOD, EDITION, STAGE, budget_pack, diagnose,
    fuse_indices, gold_cohort, is_match, load_inputs, paired_queries, ranked_indices,
    read_jsonl, resolved_gold_units, sha256,
)

BM25_SIZES = (300, 500, 700, 1000, 1500, 2000, 2500)
DENSE_SIZES = (500, 700, 1000, 1500)
METHODS = ("bm25", "dense", "rrf")
VARIANTS = ("argument", "argument_claim")


def input_meta(args: argparse.Namespace) -> dict:
    _, _, _, _, _, frozen = load_inputs(args)
    paths = {str(size): args.edition_dir / f"chunks_structural_m{size}.jsonl" for size in BM25_SIZES}
    return {
        "frozen": frozen,
        "chunk_sha256": {size: sha256(path) for size, path in paths.items()},
        "bm25_sizes": list(BM25_SIZES), "dense_sizes": list(DENSE_SIZES),
        "query_variants": list(VARIANTS), "split": "dev",
        "model": DENSE_MODEL, "query_prefix": DENSE_QUERY_PREFIX,
        "document_prefix": "", "dense_max_tokens": 512,
        "budget_max_chunks": 20, "budget_tokens": 3000,
        "budget_token_cost": "ceil(chars/3)",
        "prior_trace_sha256": sha256(args.prior_trace),
    }


def prior_rows(path: Path) -> dict[tuple[str, str, str, str], dict]:
    rows = [row for row in read_jsonl(path)
            if row["cohort"] == "all_specific" and row["article_source"] == "predicted_top10"]
    lookup = {(row["case_id"], row["gold_norm_id"], row["query_variant"], row["method"]): row for row in rows}
    if len(lookup) != len(rows) or len(lookup) != 173 * 2 * 3:
        raise ValueError("frozen m700 trace is incomplete")
    return lookup


def backfill_pack(ranked: list) -> list:
    """Keep scanning below rank 20 until 20 chunks or 3000 tokens are used."""
    packed = []
    remaining = 3000
    for chunk in ranked:
        cost = max(1, math.ceil(len(chunk.text) / 3))
        if cost <= remaining:
            packed.append(chunk)
            remaining -= cost
        if len(packed) == 20:
            break
    return packed


def evaluate(args: argparse.Namespace, meta: dict) -> dict:
    queries, cases, article_trace, _, units, _ = load_inputs(args)
    cases_by_id = {case["case_id"]: case for case in cases}
    prior = prior_rows(args.prior_trace)
    query_items = [(row["case_id"], variant, paired_queries(row["blind_query"])[variant])
                   for row in queries for variant in VARIANTS]
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    query_vectors = normalize(encoder.encode([item[2] for item in query_items], prefix=DENSE_QUERY_PREFIX))
    rows: list[dict] = []
    corpora: dict[str, dict] = {}
    for size in BM25_SIZES:
        chunks = load_chunks(args.edition_dir / f"chunks_structural_m{size}.jsonl")
        if not chunks or any(chunk.max_chunk != size or chunk.edition_id != "2026-08-04" for chunk in chunks):
            raise ValueError(f"invalid m{size} structural corpus")
        by_article: dict[str, list[int]] = defaultdict(list)
        for index, chunk in enumerate(chunks):
            articles = {article_key(norm_id) for norm_id in chunk.norm_ids}
            if len(articles) != 1 or any(norm_id not in units for norm_id in chunk.norm_ids):
                raise ValueError(f"invalid article or norm IDs in m{size}: {chunk.chunk_id}")
            by_article[next(iter(articles))].append(index)
        bm25 = Bm25Index(chunks)
        dense = None
        if size in DENSE_SIZES:
            dense = DenseIndex.load_cached(chunks, encoder, cache_dir=ANALYSIS / f"dense_exact_norm_m{size}",
                                           model_name=DENSE_MODEL, max_chunk=size)
            if dense is None:
                raise FileNotFoundError(f"corrected dense m{size} cache missing")
        corpora[str(size)] = {"chunks": len(chunks), "fingerprint": corpus_fingerprint(chunks),
                              "dense_truncated_chunks": dense.truncated if dense is not None else None}
        for (case_id, variant, query), vector in zip(query_items, query_vectors, strict=True):
            case = cases_by_id[case_id]
            gold_units = resolved_gold_units(case, units)
            if gold_cohort(gold_units) != "all_specific":
                continue
            article_order = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
            articles = article_order[:10]
            indices = sorted(index for article in articles for index in by_article.get(article, []))
            bm25_rank = ranked_indices(bm25._bm25.get_scores(tokenize(query)), indices)
            variants = {"bm25": bm25_rank}
            if dense is not None:
                dense_rank = ranked_indices(dense._vectors @ vector, indices)
                variants.update({"dense": dense_rank, "rrf": fuse_indices(dense_rank, bm25_rank)})
            for method, order in variants.items():
                ranked = [chunks[index] for index in order]
                packed = budget_pack(ranked)
                backfilled = backfill_pack(ranked)
                packed_tokens = sum(max(1, math.ceil(len(chunk.text) / 3)) for chunk in packed)
                for gold in gold_units:
                    article = article_key(gold.norm_id)
                    article_rank = article_order.index(article) + 1
                    detail = diagnose(gold, article_rank,
                                      [chunks[index] for index in by_article.get(article, [])],
                                      ranked, units)
                    row = {
                        "case_id": case_id, "case_group_id": case["case_group_id"],
                        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                        "size": size, "variant": variant, "method": method,
                        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                        "backfill_budget_hit": any(is_match(gold, chunk, units) for chunk in backfilled),
                        "packed_count": len(packed), "packed_tokens": packed_tokens,
                        "selected_chunk_ids": [chunk.chunk_id for chunk in ranked[:20]],
                        "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
                        "backfill_chunk_ids": [chunk.chunk_id for chunk in backfilled],
                        **detail,
                    }
                    rows.append(row)
                    if size == 700:
                        ref = prior[(case_id, gold.norm_id, variant, method)]
                        if (row["top_k_hit"] != ref["top_k_hit"] or row["budget_hit"] != ref["budget_hit"]
                                or row["first_loss"] != ref["first_loss"]):
                            raise ValueError(f"m700 baseline differs: {case_id}/{gold.norm_id}/{variant}/{method}")
        print(f"evaluated m{size}: {len(chunks)} chunks", flush=True)
    meta = {**meta, "corpora": corpora}
    expected = 173 * len(VARIANTS) * (len(BM25_SIZES) + 2 * len(DENSE_SIZES))
    if len(rows) != expected:
        raise ValueError(f"incomplete chunk size evaluation: {len(rows)} != {expected}")
    return {"meta": meta, "rows": rows}


def metric(rows: list[dict]) -> dict:
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    if len(rows) != 173 or len(by_case) != 130:
        raise ValueError("primary cohort changed")
    return {
        "selected": sum(row["top_k_hit"]["20"] for row in rows),
        "budget": sum(row["budget_hit"] for row in rows),
        "backfill_budget": sum(row["backfill_budget_hit"] for row in rows),
        "strict": sum(row["strict_budget_hit"] for row in rows),
        "cases_all": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
        "mean_span": statistics.mean(row["span_coverage_budget"] for row in rows),
        "mean_packed": statistics.mean(group[0]["packed_count"] for group in by_case.values()),
        "mean_tokens": statistics.mean(group[0]["packed_tokens"] for group in by_case.values()),
        "losses": dict(sorted(Counter(row["first_loss"] for row in rows).items())),
    }


def render_report(state: dict) -> str:
    rows = state["rows"]
    groups: dict[tuple[int, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["size"], row["variant"], row["method"])].append(row)
    summaries = {key: metric(group) for key, group in groups.items()}
    lines = ["# Размер структурных чанков для поиска точной нормы · dev", "",
             "Сравнение на зафиксированных 139 dev-кейсах, 130 полностью размеченных до части/пункта "
             "(173 нормы). Статьи — прежний top-10, запросы и корпус закона той же редакции. "
             "Основной запрос `argument_claim` включает проверенный фрагмент оспариваемого условия "
             "из документа извещения; `argument` — контроль без него. "
             "Одинаковый лимит: до 20 чанков и 3000 условных токенов `ceil(chars/3)`. "
             "Holdout и рабочий pipeline не затронуты.", "",
             "Структурные чанки различаются только пределом символов; overlap окон 200. "
             "Новые dense-кеши построены по исправленному корпусу. Рейтинг статей сохранён "
             "из `article23_cards_dev.json`, для всех размеров одинаков. "
             "`m700` по каждому gold-указанию сверен с предыдущим trace. "
             "«В бюджете» — прежний pack: смотрит только первые 20 и пропускает не вмещающиеся чанки. "
             "«С добором» — контроль упаковки: смотрит глубже, пока не наберёт 20 чанков "
             "или не исчерпает 3000 токенов. Остальные столбцы относятся к прежнему pack.", "",
             "## BM25: все доступные размеры", "",
             "| Размер | Чанков в корпусе | Норм @20 | Норм в бюджете | С добором | Все нормы в бюджете | Строгий ID | Покрытие текста | Среднее чанков / токенов |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for size in BM25_SIZES:
        item = summaries[(size, "argument_claim", "bm25")]
        lines.append(f"| `m{size}` | {state['meta']['corpora'][str(size)]['chunks']} | "
                     f"{item['selected']}/173 | {item['budget']}/173 | {item['backfill_budget']}/173 | {item['cases_all']}/130 | "
                     f"{item['strict']}/173 | {item['mean_span']:.3f} | "
                     f"{item['mean_packed']:.1f} / {item['mean_tokens']:.0f} |")
    lines += ["", "## Dense и равновесный RRF", "",
              "BM25 и dense ранжируют один и тот же корпус данного размера; RRF k=30, веса 1:1.", "",
              "| Размер | Метод | Норм @20 | Норм в бюджете | С добором | Все нормы в бюджете | Строгий ID | Покрытие текста | Среднее чанков / токенов |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for size in DENSE_SIZES:
        for method in ("dense", "rrf"):
            item = summaries[(size, "argument_claim", method)]
            lines.append(f"| `m{size}` | `{method}` | {item['selected']}/173 | {item['budget']}/173 | "
                         f"{item['backfill_budget']}/173 | {item['cases_all']}/130 | {item['strict']}/173 | {item['mean_span']:.3f} | "
                         f"{item['mean_packed']:.1f} / {item['mean_tokens']:.0f} |")
    lines += ["", "## Вклад фрагмента извещения", "",
              "Сравниваются одни и те же кейсы и порядок статей; меняется только добавление "
              "проверенного `claim` в запрос к чанкам.", "",
              "| Размер, метод | Аргумент | Аргумент + claim | Вернулось / потерялось после бюджета |",
              "|---|---:|---:|---:|"]
    for size in DENSE_SIZES:
        for method in ("bm25", "dense", "rrf"):
            old = {(row["case_id"], row["gold_norm_id"]): row
                   for row in groups[(size, "argument", method)]}
            new = groups[(size, "argument_claim", method)]
            rescued = sum(row["budget_hit"] and not old[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in new)
            harmed = sum(not row["budget_hit"] and old[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in new)
            lines.append(f"| `m{size}` `{method}` | {summaries[(size, 'argument', method)]['budget']}/173 | "
                         f"{summaries[(size, 'argument_claim', method)]['budget']}/173 | +{rescued} / -{harmed} |")
    baseline = {(row["case_id"], row["gold_norm_id"]): row
                for row in groups[(700, "argument_claim", "rrf")]}
    baseline_case = defaultdict(list)
    for row in baseline.values():
        baseline_case[row["case_id"]].append(row)
    case_ids = sorted(baseline_case)
    group_ids = [baseline_case[case_id][0]["case_group_id"] for case_id in case_ids]
    baseline_recall = [statistics.mean(row["budget_hit"] for row in baseline_case[case_id]) for case_id in case_ids]
    lines += ["", "## Парное сравнение с `m700` RRF", "",
              "Оценка на тех же 130 кейсах; доверительный интервал — bootstrap по группам "
              "для разницы средней доли норм в бюджете. Это исследование на dev, "
              "не оценка обобщения выбранного размера.", "",
              "| Размер | Норм в бюджете | Вернулось / потерялось | Разница по кейсам, 95% ДИ |",
              "|---|---:|---:|---:|"]
    for size in DENSE_SIZES:
        candidate = groups[(size, "argument_claim", "rrf")]
        by_case: dict[str, list[dict]] = defaultdict(list)
        for row in candidate:
            by_case[row["case_id"]].append(row)
        rescued = sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in candidate)
        harmed = sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in candidate)
        values = [statistics.mean(row["budget_hit"] for row in by_case[case_id]) for case_id in case_ids]
        ci = paired_group_bootstrap(baseline_recall, values, group_ids, samples=5000, seed=20261201)
        item = summaries[(size, "argument_claim", "rrf")]
        lines.append(f"| `m{size}` | {item['budget']}/173 | +{rescued} / -{harmed} | "
                     f"{ci.mean_delta:+.3f} [{ci.low:+.3f}; {ci.high:+.3f}] |")
    m700_rrf = groups[(700, "argument_claim", "rrf")]
    if summaries[(700, "argument_claim", "rrf")]["budget"] != 61 or summaries[(700, "argument_claim", "rrf")]["cases_all"] != 40:
        raise ValueError("frozen m700 RRF aggregates changed")
    m700_chunks = {chunk.chunk_id: chunk for chunk in load_chunks(EDITION / "chunks_structural_m700.jsonl")}
    units = {unit.norm_id: unit for unit in (NormUnit.model_validate(row)
             for row in read_jsonl(EDITION / "norm_units.jsonl"))}
    backfill_cases: dict[str, list[dict]] = defaultdict(list)
    backfill_coverages = []
    backfill_strict = 0
    rescued_rows = []
    for row in m700_rrf:
        backfill_cases[row["case_id"]].append(row)
        gold = units[row["gold_norm_id"]]
        pack = [m700_chunks[chunk_id] for chunk_id in row["backfill_chunk_ids"]]
        coverage = covered_fraction(pack, (gold.char_start, gold.char_end))
        backfill_coverages.append(coverage)
        backfill_strict += any(gold.norm_id in chunk.norm_ids for chunk in pack)
        if row["backfill_budget_hit"] and not row["budget_hit"]:
            rescued_rows.append((row, coverage))
    backfill_all = sum(all(row["backfill_budget_hit"] for row in case_rows)
                       for case_rows in backfill_cases.values())
    partial_rescues = sum(coverage < 0.1 for _, coverage in rescued_rows)
    lines += ["", "## Отдельный эффект упаковки", "",
              f"Для того же `m700` RRF просмотр выдачи глубже top-20 повышает иерархическое "
              f"попадание после бюджета с 61/173 до {summaries[(700, 'argument_claim', 'rrf')]['backfill_budget']}/173 "
              f"и число кейсов со всеми нормами с 40/130 до {backfill_all}/130. "
              f"Добавлено {len(rescued_rows)} попаданий, потерь нет: прежний pack остаётся "
              "подмножеством расширенного. Строгий ID: 53/173 → "
              f"{backfill_strict}/173; среднее покрытие исходного текста: 0.248 → "
              f"{statistics.mean(backfill_coverages):.3f}. "
              f"У {partial_rescues} из {len(rescued_rows)} новых иерархических попаданий "
              "покрыто менее 10% текста gold-части; их нельзя считать полноценными цитатами.", "",
              "## Вывод", "",
              "Возврат `m1500` как корпуса финальных evidence-чанков не улучшил качество "
              "при фиксированных статьях и бюджете: RRF даёт 51/173 норм против 61/173 "
              "у `m700`; в парном сравнении +1 / -11. BM25 по `m1500` тоже ниже `m700` "
              "(36/173 против 50/173). `m500` и `m700` близки, уверенного выигрыша "
              "смены размера по этим dev-данным нет. Роль `m1500` в старом отборе "
              "статей здесь не проверялась: порядок статей был зафиксирован. "
              "Оспариваемый фрагмент извещения включён в `argument_claim`; прочие "
              "контекстные фрагменты извещения в запрос не добавлялись. "
              "Добор кандидатов при `m700` выглядит полезнее изменения размера, "
              "но три новых попадания уровня части имеют неполное покрытие текста. "
              "До внедрения нужна проверка цитат и правила отбора таких фрагментов."]
    lines += ["", "## Воспроизведение", "",
              "```bash", ".venv/bin/python scripts/eval_chunk_size_dev.py",
              ".venv/bin/python scripts/eval_chunk_size_dev.py --report-only", "```", "",
              "Покейсовые результаты: gitignored `data/analysis/chunk_size_dev.json`. "
              "SHA-256 корпусов и статус усечения dense:", ""]
    for size in BM25_SIZES:
        corpus = state["meta"]["corpora"][str(size)]
        truncated = corpus["dense_truncated_chunks"]
        lines.append(f"- `m{size}`: `{state['meta']['chunk_sha256'][str(size)]}`; "
                     f"dense truncated: {truncated if truncated is not None else 'не оценивалось'}")
    lines += ["", "Хеши общих входов:", ""]
    for name, digest in state["meta"]["frozen"]["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.append(f"- `prior_trace`: `{state['meta']['prior_trace_sha256']}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ANALYSIS / "article_condition_queries.jsonl")
    parser.add_argument("--combined-cases", type=Path, default=ANALYSIS / "simple_scenario_combined.jsonl")
    parser.add_argument("--article-ranking", type=Path, default=ANALYSIS / "article23_cards_dev.json")
    parser.add_argument("--edition-dir", type=Path, default=EDITION)
    parser.add_argument("--dense-model", type=Path, default=ANALYSIS / "models/bge-m3-russian-legal")
    parser.add_argument("--prior-trace", type=Path, default=ANALYSIS / "exact_norm_funnel_dev.jsonl")
    parser.add_argument("--out", type=Path, default=ANALYSIS / "chunk_size_dev.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/chunk_size_dev.md")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(ANALYSIS.resolve()):
        raise ValueError("trace must stay in gitignored data/analysis")
    meta = input_meta(args)
    if args.report_only:
        state = json.loads(args.out.read_text(encoding="utf-8"))
        if any(state["meta"].get(key) != value for key, value in meta.items()):
            raise ValueError("saved experiment inputs differ")
    else:
        state = evaluate(args, meta)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(state), encoding="utf-8")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
