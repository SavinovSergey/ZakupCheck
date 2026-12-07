#!/usr/bin/env python3
"""Dev-only merge of local dense chunk rankings under a fixed article top-10.

No gold enters candidate selection. Case-level results stay in gitignored data/.
The article order, m700 corpus, query and diagnostic context budget are frozen.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.chunking_roles import covered_fraction  # noqa: E402
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize  # noqa: E402
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX  # noqa: E402
from index.recall import article_key  # noqa: E402
from schemas.corpus import Chunk, NormUnit  # noqa: E402
from scripts.eval_exact_norm_funnel import (  # noqa: E402
    ANALYSIS, ARTICLE_METHOD, EDITION, MAX_CHUNKS, STAGE, TOKEN_BUDGET,
    budget_pack, fuse_indices, gold_cohort, is_match, load_inputs,
    ranked_indices, read_jsonl, resolved_gold_units, sha256,
)

DEPTHS = (10, 20, 40)
POWERS = (1, 2)
BASELINES = ("global_rrf", "global_dense")
METHODS = BASELINES + tuple(f"article_p{power}_d{depth}" for power in POWERS for depth in DEPTHS)


def article_dense_rankings(scores: np.ndarray, articles: list[str], by_article: dict[str, list[int]]) -> dict[str, list[int]]:
    """Dense order inside each predicted article, without labels or oracle filtering."""
    if len(articles) != len(set(articles)):
        raise ValueError("duplicate predicted article")
    result: dict[str, list[int]] = {}
    for article in articles:
        indices = by_article.get(article, [])
        if not indices:
            raise ValueError(f"predicted article has no m700 chunks: {article}")
        result[article] = ranked_indices(scores, indices)
    return result


def merge_by_article_rank(local: dict[str, list[int]], articles: list[str], *, depth: int, power: int) -> list[int]:
    """Rank each candidate by article_rank**power × local_chunk_rank.

    Lower score wins; ties prefer the higher-ranked article, then local rank,
    then corpus position. This is a fixed scheduling rule, not fitted on gold.
    """
    if depth <= 0 or power not in POWERS or len(articles) != len(set(articles)):
        raise ValueError("invalid depth, power or article order")
    candidates: list[tuple[int, int, int, int]] = []
    for article_rank, article in enumerate(articles, 1):
        order = local[article]
        for local_rank, index in enumerate(order[:depth], 1):
            candidates.append((article_rank**power * local_rank, article_rank, local_rank, index))
    if len({item[3] for item in candidates}) != len(candidates):
        raise ValueError("chunk appears in more than one article")
    return [index for *_, index in sorted(candidates)]


def first_matching_rank(gold: NormUnit, order: list[int], chunks: list[Chunk], units: dict[str, NormUnit], *, strict: bool = False) -> int | None:
    return next((rank for rank, index in enumerate(order, 1)
                 if (gold.norm_id in chunks[index].norm_ids if strict else is_match(gold, chunks[index], units))), None)


def prior_baselines(path: Path) -> dict[tuple[str, str, str], dict]:
    selected = [row for row in read_jsonl(path)
                if row["query_variant"] == "argument_claim" and row["article_source"] == "predicted_top10"
                and row["method"] in ("dense", "rrf")]
    lookup = {(row["case_id"], row["gold_norm_id"], row["method"]): row for row in selected}
    if len(selected) != len(lookup) or len(lookup) != 356:
        raise ValueError("expected 178 gold labels for each of the two frozen baselines")
    return lookup


def evaluate(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    queries, cases, article_trace, chunks, units, meta = load_inputs(args)
    prior = prior_baselines(args.prior_trace)
    meta.update({
        "experiment": "global dense/RRF baselines and fixed article-rank product schedule for local dense candidates",
        "query_variant": "argument_claim", "article_count": 10,
        "depths": list(DEPTHS), "article_rank_powers": list(POWERS),
        "methods": list(METHODS), "prior_trace_sha256": sha256(args.prior_trace),
        "gold_used_in_selection": False,
    })
    chunk_articles = [article_key(chunk.norm_ids[0]) for chunk in chunks]
    if any(any(article_key(norm_id) != chunk_articles[index] for norm_id in chunk.norm_ids)
           for index, chunk in enumerate(chunks)):
        raise ValueError("experiment requires single-article structural chunks")
    by_article: dict[str, list[int]] = defaultdict(list)
    for index, article in enumerate(chunk_articles):
        by_article[article].append(index)
    encoder = SentenceTransformerEncoder(str(args.dense_model), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=args.cache_dir,
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("corrected m700 dense cache missing; run eval_exact_norm_funnel.py")
    bm25 = Bm25Index(chunks)
    query_vectors = normalize(encoder.encode([row["blind_query"] for row in queries], prefix=DENSE_QUERY_PREFIX))
    cases_by_id = {case["case_id"]: case for case in cases}
    rows: list[dict] = []
    for query_row, vector in zip(queries, query_vectors, strict=True):
        case_id = query_row["case_id"]
        case = cases_by_id[case_id]
        gold_units = resolved_gold_units(case, units)
        cohort = gold_cohort(gold_units)
        article_order = article_trace["rankings"][case_id + ":blind"][STAGE][ARTICLE_METHOD]
        articles = article_order[:10]
        dense_scores = dense._vectors @ vector
        bm25_scores = bm25._bm25.get_scores(tokenize(query_row["blind_query"]))
        candidates = sorted(index for article in articles for index in by_article.get(article, []))
        global_dense = ranked_indices(dense_scores, candidates)
        global_bm25 = ranked_indices(bm25_scores, candidates)
        local = article_dense_rankings(dense_scores, articles, by_article)
        variants = {
            "global_rrf": fuse_indices(global_dense, global_bm25),
            "global_dense": global_dense,
            **{f"article_p{power}_d{depth}": merge_by_article_rank(local, articles, depth=depth, power=power)
               for power in POWERS for depth in DEPTHS},
        }
        for method in METHODS:
            order = variants[method]
            selected = [chunks[index] for index in order[:MAX_CHUNKS]]
            packed = budget_pack(selected)
            selected_ids = {chunk.chunk_id for chunk in selected}
            packed_ids = {chunk.chunk_id for chunk in packed}
            if not packed_ids <= selected_ids:
                raise ValueError("budget pack contains a chunk outside selected top-20")
            article_counts = Counter(chunk_articles[index] for index in order[:MAX_CHUNKS])
            depth = None if method in BASELINES else int(method.split("_d")[-1])
            for gold in gold_units:
                if gold.level == "article":
                    continue
                article = article_key(gold.norm_id)
                article_rank = article_order.index(article) + 1
                local_rank = first_matching_rank(gold, local[article], chunks, units) if article_rank <= 10 else None
                candidate_hit = article_rank <= 10 and (depth is None or local_rank <= depth)
                selected_rank = first_matching_rank(gold, order[:MAX_CHUNKS], chunks, units)
                budget_hit = any(is_match(gold, chunk, units) for chunk in packed)
                strict_budget_hit = any(gold.norm_id in chunk.norm_ids for chunk in packed)
                if article_rank > 10:
                    reason = "article_top10_miss"
                elif not candidate_hit:
                    reason = "local_depth_miss"
                elif selected_rank is None:
                    reason = "merge_top20_miss"
                elif not budget_hit:
                    reason = "budget_miss"
                else:
                    reason = "found"
                matching = selected[selected_rank - 1] if selected_rank is not None else None
                rows.append({
                    "case_id": case_id, "case_group_id": case["case_group_id"], "cohort": cohort,
                    "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                    "gold_article": article, "article_rank": article_rank, "method": method,
                    "local_dense_rank": local_rank, "candidate_hit": candidate_hit,
                    "selected_rank": selected_rank, "selected_hit": selected_rank is not None,
                    "budget_hit": budget_hit, "strict_budget_hit": strict_budget_hit,
                    "first_loss": reason,
                    "span_coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                    "matching_chunk_id": matching.chunk_id if matching else None,
                    "matching_chunk_text": matching.text if matching else None,
                    "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
                    "budget_chunk_ids": [chunk.chunk_id for chunk in packed],
                    "top20_article_counts": dict(article_counts),
                })
                if method in BASELINES:
                    ref = prior[(case_id, gold.norm_id, "rrf" if method == "global_rrf" else "dense")]
                    expected_reason = "merge_top20_miss" if ref["first_loss"] == "chunk_top20_miss" else ref["first_loss"]
                    if ((selected_rank is not None) != ref["top_k_hit"]["20"]
                            or budget_hit != ref["budget_hit"]
                            or reason != expected_reason):
                        raise ValueError(f"baseline differs from exact norm trace: {case_id}/{gold.norm_id}/{method}")
    if len(rows) != 178 * len(METHODS):
        raise ValueError("incomplete exact-label experiment")
    primary = [row for row in rows if row["cohort"] == "all_specific"]
    if len({row["case_id"] for row in primary}) != 130:
        raise ValueError("primary cohort changed")
    meta["cases"] = len(queries)
    meta["primary_cases"] = 130
    meta["primary_labels"] = 173
    return meta, rows


def summarize(rows: list[dict]) -> dict[str, dict]:
    primary = [row for row in rows if row["cohort"] == "all_specific"]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in primary:
        grouped[row["method"]].append(row)
    baseline = {(row["case_id"], row["gold_norm_id"]): row for row in grouped["global_rrf"]}
    output: dict[str, dict] = {}
    for method in METHODS:
        sample = grouped[method]
        if len(sample) != 173 or len({row["case_id"] for row in sample}) != 130:
            raise ValueError(f"incomplete primary sample: {method}")
        by_case: dict[str, list[dict]] = defaultdict(list)
        for row in sample:
            by_case[row["case_id"]].append(row)
        output[method] = {
            "candidate_hit": sum(row["candidate_hit"] for row in sample),
            "selected_hit": sum(row["selected_hit"] for row in sample),
            "budget_hit": sum(row["budget_hit"] for row in sample),
            "strict_budget_hit": sum(row["strict_budget_hit"] for row in sample),
            "cases_all_selected": sum(all(row["selected_hit"] for row in group) for group in by_case.values()),
            "cases_all_budget": sum(all(row["budget_hit"] for row in group) for group in by_case.values()),
            "mean_span_coverage_budget": statistics.mean(row["span_coverage_budget"] for row in sample),
            "rescued": sum(row["budget_hit"] and not baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample),
            "harmed": sum(not row["budget_hit"] and baseline[(row["case_id"], row["gold_norm_id"])]["budget_hit"] for row in sample),
            "losses": dict(sorted(Counter(row["first_loss"] for row in sample).items())),
        }
    return output


def render_report(meta: dict, rows: list[dict]) -> str:
    data = summarize(rows)
    baseline = data["global_rrf"]
    primary = [row for row in rows if row["cohort"] == "all_specific"]
    misses = {(row["case_id"], row["gold_norm_id"]) for row in primary
              if row["method"] == "global_rrf" and row["first_loss"] == "merge_top20_miss"}
    if len(misses) != 92:
        raise ValueError("frozen RRF baseline must have 92 chunk top-20 losses")
    by_key = {(row["case_id"], row["gold_norm_id"], row["method"]): row for row in primary}
    lines = [
        "# Объединение локальных dense-кандидатов · dev", "",
        "Проверка на 139 dev-кейсах, фиксированном top-10 статей и структурных чанках `m700`. "
        "Основная метрика: 130 кейсов со всеми gold-нормами на уровне части/пункта "
        "(173 указания). Holdout, генератор и рабочий pipeline не затронуты.", "",
        "Запрос к чанкам — исходный `argument_claim`; рейтинг статей тот же `verbatim_facet_dense` / "
        "`rrf_summary_dense_bm25`. Для каждой из десяти статей dense ранжирует все её чанки. "
        "После глубины 10/20/40 кандидаты объединяются по произведению "
        "`article_rank^p × local_chunk_rank` (меньше — раньше), где p=1 или p=2. "
        "При равенстве выше ставится статья с лучшим исходным рангом. "
        "Это заранее заданные правила распределения мест, без gold в выборе кандидатов. "
        "Контроли — прежние глобальные RRF и dense. Все варианты получают максимум "
        "20 чанков, затем жадно укладываются в 3000 токенов по `ceil(chars/3)`.", "",
        "| Слияние | Норм в кандидатах | Норм @20 | Норм в бюджете | Все нормы в бюджете | Строгий ID в бюджете | + / − к RRF |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = data[method]
        lines.append(f"| `{method}` | {item['candidate_hit']}/173 | {item['selected_hit']}/173 | "
                     f"{item['budget_hit']}/173 | {item['cases_all_budget']}/130 | "
                     f"{item['strict_budget_hit']}/173 | +{item['rescued']} / -{item['harmed']} |")
    lines += ["", f"Исходный RRF воспроизведён покейсово: {baseline['selected_hit']}/173 @20, "
              f"{baseline['budget_hit']}/173 в бюджете и {baseline['cases_all_budget']}/130 полных кейсов. "
              "Глобальный dense тоже сверен со старым trace. Рейтинг статей не менялся; квоты не применялись.", "",
              "## Первые причины потери", "",
              "| Слияние | Статья вне top-10 | Ниже локальной глубины | В кандидатах, вне общего top-20 | В top-20, вне бюджета | Найдено |",
              "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        losses = data[method]["losses"]
        lines.append(f"| `{method}` | " + " | ".join(str(losses.get(reason, 0)) for reason in
                     ("article_top10_miss", "local_depth_miss", "merge_top20_miss", "budget_miss", "found")) + " |")
    lines += ["", "## Из 92 прежних пропусков общего top-20", "",
              "| Слияние | Есть в локальном пуле | В общем top-20 | В бюджете |",
              "|---|---:|---:|---:|"]
    for method in METHODS:
        sample = [by_key[(case_id, norm_id, method)] for case_id, norm_id in sorted(misses)]
        lines.append(f"| `{method}` | {sum(row['candidate_hit'] for row in sample)}/92 | "
                     f"{sum(row['selected_hit'] for row in sample)}/92 | "
                     f"{sum(row['budget_hit'] for row in sample)}/92 |")
    lines += ["", "## Почему слияние теряет нормы", "",
              "Среднее число разных статей среди 20 отобранных чанков и распределение обменов "
              "с исходным RRF по позиции gold-статьи:", "",
              "| Слияние | Статей в top-20, среднее | Возвращено: статьи 1–3 / 4–10 | Потеряно: статьи 1–3 / 4–10 |",
              "|---|---:|---:|---:|"]
    baseline_by_key = {(row["case_id"], row["gold_norm_id"]): row for row in primary
                       if row["method"] == "global_rrf"}
    for method in ("global_rrf", "article_p1_d20", "article_p2_d20"):
        sample = [row for row in primary if row["method"] == method]
        one_per_case = {row["case_id"]: row for row in sample}
        mean_articles = statistics.mean(len(row["top20_article_counts"]) for row in one_per_case.values())
        rescued = [row for row in sample if row["budget_hit"] and not baseline_by_key[(row["case_id"], row["gold_norm_id"])]["budget_hit"]]
        harmed = [row for row in sample if not row["budget_hit"] and baseline_by_key[(row["case_id"], row["gold_norm_id"])]["budget_hit"]]
        lines.append(f"| `{method}` | {mean_articles:.2f} | "
                     f"{sum(row['article_rank'] <= 3 for row in rescued)} / {sum(row['article_rank'] > 3 for row in rescued)} | "
                     f"{sum(row['article_rank'] <= 3 for row in harmed)} / {sum(row['article_rank'] > 3 for row in harmed)} |")
    best = max(METHODS, key=lambda method: (data[method]["budget_hit"], data[method]["cases_all_budget"]))
    lines += ["", "При p=1 отбор распределяется шире и чаще вытесняет нормы из статей с рангом 4–10. "
              "При p=2 кандидаты концентрируются в первых статьях и теряют ещё больше норм из остальных. "
              "Увеличение локальной глубины с 20 до 40 добавляет кандидатов, но не меняет выбранный "
              "top-20 при обоих правилах.", "",
              "## Интерпретация", "",
              f"Лучший по числу найденных норм в этой диагностической сетке — `{best}`: "
              f"{data[best]['budget_hit']}/173 в бюджете, "
              f"{data[best]['cases_all_budget']}/130 кейсов со всеми нормами. "
              "Это результат на dev, по которому нельзя оценить обобщение выбранного правила. "
              "Числа по локальному пулу показывают доступность кандидата, а общий top-20 и "
              "бюджет — фактический результат второго этапа. Простое слияние локальных dense-рангов "
              "не улучшает baseline и не годится для внедрения. Следующий диагностический шаг — "
              "добавить к поисковому представлению чанков контекст статьи и части и проверить reranker "
              "в фиксированном top-10 статей, "
              "считая одновременно возвращённые и потерянные нормы после бюджета.", "",
              "## Воспроизведение", "",
              "```bash", ".venv/bin/python scripts/eval_dense_article_merge.py",
              ".venv/bin/python scripts/eval_dense_article_merge.py --report-only", "```", "",
              "Покейсовые результаты и выбранные chunk ID: gitignored "
              "`data/analysis/dense_article_merge_dev.jsonl`; метаданные: соседний `.meta.json`. "
              "Хеши всех фиксированных входов:", ""]
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [f"- `prior_trace`: `{meta['prior_trace_sha256']}`",
              f"- `chunk_fingerprint`: `{meta['chunk_fingerprint']}`", ""]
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
    parser.add_argument("--out", type=Path, default=ANALYSIS / "dense_article_merge_dev.jsonl")
    parser.add_argument("--meta", type=Path, default=ANALYSIS / "dense_article_merge_dev.meta.json")
    parser.add_argument("--report", type=Path, default=ROOT / "evals/reports/dense_article_merge_dev.md")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(ANALYSIS.resolve()) or not args.meta.resolve().is_relative_to(ANALYSIS.resolve()):
        raise ValueError("case-level trace must stay in gitignored data/analysis")
    if args.report_only:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        actual = {"norm_units": sha256(args.edition_dir / "norm_units.jsonl"),
                  "chunks": sha256(args.edition_dir / "chunks_structural_m700.jsonl"),
                  "queries": sha256(args.queries), "article_ranking": sha256(args.article_ranking),
                  "combined_cases": sha256(args.combined_cases)}
        if (meta["input_sha256"] != actual or meta["prior_trace_sha256"] != sha256(args.prior_trace)
                or meta["trace_sha256"] != sha256(args.out)):
            raise ValueError("frozen input or experiment trace changed")
        rows = read_jsonl(args.out)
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
