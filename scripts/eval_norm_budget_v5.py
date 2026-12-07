"""Dev-only budget-aware selection on the frozen v4 representative pool.

Reuses embeddings, never changes queries, article rankings, quotes or norm IDs.
Gold is read only after all packs for a case have been selected.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import statistics

import numpy as np

from scripts import eval_norm_search_ablation_v4 as e
from index.dense import cache_paths

OUT = e.inputs.ANALYSIS / "norm_budget_v5"
REPORT = e.inputs.ROOT / "evals/reports/norm_budget_v5.md"
PROTOCOL = {
    "articles": 5, "query_window": 8192, "max_chunks": 20, "budget": 3000,
    "cost": "max(1, ceil(len(original_chunk_text)/3))",
    "utility": "1/(30+dense_global_rank) + 1/(30+bm25_global_rank)",
    "pool_sizes": [20, 40], "penalty_powers": [0.25, 0.5],
    "knapsack_protected_heads": [0, 10],
    "depth_control": "greedy original RRF top40, same 20/3000 output limits",
    "safe_dense": "preserve baseline pack, append up to 3 dense top10 candidates that fit",
    "selection": "fixed exploratory dev grid, no holdout or gold-dependent selection",
}


def greedy(order, costs, budget=3000, slots=20):
    selected = []
    for i in order:
        if i not in selected and costs[i] <= budget and len(selected) < slots:
            selected.append(i)
            budget -= costs[i]
    return selected


def safe_dense(base_pack, dense, costs, budget=3000, slots=20, limit=3):
    result = list(base_pack)
    remaining = budget - sum(costs[i] for i in result)
    for i in dense[:10]:
        if i not in result and costs[i] <= remaining and len(result) < slots:
            result.append(i)
            remaining -= costs[i]
            if len(result) - len(base_pack) == limit:
                break
    return result


def knapsack(order, costs, utility, protected=0, budget=3000, slots=20):
    """Exact 0/1 sum-utility maximum with both cost and count constraints."""
    head = list(order[:protected])
    budget -= sum(costs[i] for i in head)
    slots -= len(head)
    if budget < 0 or slots < 0:
        raise ValueError("protected head exceeds budget")
    tail = order[protected:]
    dp = np.full((slots + 1, budget + 1), -np.inf)
    dp[0, 0] = 0
    decisions = []
    for i in tail:
        take = np.zeros_like(dp, dtype=bool)
        cost = costs[i]
        if cost <= budget and slots:
            candidate = dp[:-1, :budget + 1 - cost] + utility[i]
            take[1:, cost:] = candidate > dp[1:, cost:]
            dp[1:, cost:] = np.maximum(dp[1:, cost:], candidate)
        decisions.append(take)
    n, remaining = np.unravel_index(np.argmax(dp), dp.shape)
    chosen = []
    for i, take in reversed(list(zip(tail, decisions))):
        if take[n, remaining]:
            chosen.append(i)
            n -= 1
            remaining -= costs[i]
    assert n == 0 and remaining == 0
    chosen_set = set(head + chosen)
    return [i for i in order if i in chosen_set]


def main():
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    meta = json.loads((e.DIR / "results.meta.json").read_text())
    assert all(meta["manifest"]["inputs"][k] == v for k, v in hashes.items())
    assert e.norm.sha256(e.DIR / "results.jsonl") == meta["trace_sha256"]
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, c in enumerate(chunks):
        for article in {e.article_key(n) for n in c.norm_ids}:
            by_article[article].append(i)
    queries = {q["case_id"]: q for q in queries}
    rows, packs, embedding_hashes = [], [], {}
    paths = sorted(e.DIR.glob("case_*.json"))
    assert len(paths) == 129
    primary = {cid for cid, case in cases.items()
               if e.norm.gold_cohort(e.norm.resolved_gold_units(case, units)) == "all_specific"}
    seen = set()
    for number, path in enumerate(paths, 1):
        assert e.norm.sha256(path) == meta["case_sha256"][path.name]
        saved = json.loads(path.read_text())
        cid = saved["case_id"]
        assert cid not in seen and cid in primary
        seen.add(cid)
        vectors = []
        for text in saved["query_views"]["full"]:
            vp = e.DIR / "embeddings" / (e.digest([
                meta["manifest"]["inputs"]["model"], 8192, e.DENSE_QUERY_PREFIX, text]) + ".npy")
            vectors.append(np.load(vp, allow_pickle=False))
            embedding_hashes[vp.name] = e.norm.sha256(vp)
        dense = (raw @ e.normalize(np.stack(vectors)).T).max(axis=1)
        lexical = bm25.get_scores(e.tokenize(queries[cid]["blind_query"]))
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        stages, _ = e.stage_rankings(chunks, indices, articles, by_article, lexical, dense)
        order, dense_order = stages["bm25", "rrf"], stages["bm25", "dense"]
        utility = defaultdict(float)
        for channel in ("dense", "bm25"):
            for rank, i in enumerate(stages["all_chunks", channel], 1):
                utility[i] += 1 / (30 + rank)
        base_pack = greedy(order[:20], costs)
        old_order, _ = e.insert_reserve(order, dense_order[:10], 3)
        # All choices made before reading case gold.
        variants = {
            "baseline": (order[:20], base_pack),
            "backfill_pool40": (order[:40], greedy(order[:40], costs)),
            "old_dense_reserve": (old_order[:20], greedy(old_order[:20], costs)),
            "safe_dense_fill": (list(dict.fromkeys(order[:20] + dense_order[:10])),
                                safe_dense(base_pack, dense_order, costs)),
        }
        for depth in PROTOCOL["pool_sizes"]:
            pool = order[:depth]
            for alpha in PROTOCOL["penalty_powers"]:
                penalized = sorted(pool, key=lambda i: (-utility[i] / costs[i] ** alpha, i))
                variants[f"length_{alpha}_pool{depth}"] = (pool, greedy(penalized, costs))
            for head in PROTOCOL["knapsack_protected_heads"]:
                variants[f"knapsack_head{head}_pool{depth}"] = (
                    pool, knapsack(pool, costs, utility, protected=head))
        reference = {r["gold_norm_id"]: r for r in saved["rows"] if r["method"] == "baseline"}
        old_pack = next(r["packed"] for r in saved["case_results"] if r["method"] == "baseline")
        assert [chunks[i].chunk_id for i in base_pack] == old_pack
        prior_reserve = next(r["packed"] for r in saved["case_results"] if r["method"] == "dense_reserve")
        assert [chunks[i].chunk_id for i in variants["old_dense_reserve"][1]] == prior_reserve
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for method, (pool, selected) in variants.items():
            assert len(selected) == len(set(selected)) <= 20
            assert sum(costs[i] for i in selected) <= 3000 and set(selected) <= set(pool)
            packed = [chunks[i] for i in selected]
            packs.append({"case_id": cid, "method": method,
                          "pool": [chunks[i].chunk_id for i in pool],
                          "selected": [chunks[i].chunk_id for i in selected],
                          "tokens": sum(costs[i] for i in selected),
                          "added": [chunks[i].chunk_id for i in selected if i not in base_pack],
                          "removed": [chunks[i].chunk_id for i in base_pack if i not in selected]})
            for gold in golds:
                ref = reference[gold.norm_id]
                hit = any(e.norm.is_match(gold, c, units) for c in packed)
                pool_hit = any(e.norm.is_match(gold, chunks[i], units) for i in pool)
                if not ref["available"]:
                    loss = "no_structural_chunk"
                elif ref["article_rank"] is None or ref["article_rank"] > 5:
                    loss = "article_top5_miss"
                elif hit:
                    loss = "found"
                elif not pool_hit:
                    loss = "candidate_pool_miss"
                else:
                    loss = "budget_selection_miss"
                strict = any(gold.norm_id in c.norm_ids for c in packed)
                coverage = e.norm.covered_fraction(packed, (gold.char_start, gold.char_end))
                if method == "baseline":
                    assert (hit, strict, coverage) == (ref["budget_hit"], ref["strict_budget_hit"],
                                                      ref["span_coverage_budget"])
                rows.append({"case_id": cid, "case_group_id": cases[cid]["case_group_id"],
                             "method": method, "gold_norm_id": gold.norm_id,
                             "budget_hit": hit, "strict_budget_hit": strict,
                             "span_coverage_budget": coverage, "pool_hit": pool_hit,
                             "first_loss": loss, "baseline_rank": ref["hierarchy_rank"],
                             "selected_matches": [{"id": c.chunk_id, "text": c.text} for c in packed
                                                  if e.norm.is_match(gold, c, units)]})
        if number % 20 == 0:
            print(f"evaluated {number}/129", flush=True)
    assert seen == primary
    OUT.mkdir(exist_ok=True)
    for name, data in (("rows", rows), ("packs", packs)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    summary = summarize(rows, packs)
    manifest = {"protocol": PROTOCOL, "inputs": hashes, "source_trace": meta["trace_sha256"],
                "source_cases": meta["case_sha256"], "raw_vectors_sha256": e.norm.sha256(raw_path),
                "query_vectors_sha256": embedding_hashes, "script_sha256": e.norm.sha256(Path(__file__)),
                "rows_sha256": e.norm.sha256(OUT / "rows.jsonl"),
                "packs_sha256": e.norm.sha256(OUT / "packs.jsonl"), "summary": summary}
    (OUT / "meta.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_report(summary, rows, manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def summarize(rows, packs):
    baseline = {(r["case_id"], r["gold_norm_id"]): r for r in rows if r["method"] == "baseline"}
    assert len(baseline) == 164 and sum(r["budget_hit"] for r in baseline.values()) == 83
    summary = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == method]
        pp = [p for p in packs if p["method"] == method]
        grouped = defaultdict(list)
        for r in rr:
            grouped[r["case_id"]].append(r)
        assert len(rr) == 164 and len(grouped) == len(pp) == 129
        groups = [grouped[i] for i in sorted(grouped)]
        ci = e.paired_group_bootstrap(
            [statistics.mean(baseline[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in g) for g in groups],
            [statistics.mean(r["budget_hit"] for r in g) for g in groups],
            [g[0]["case_group_id"] for g in groups], samples=2000)
        summary[method] = {
            "norms": sum(r["budget_hit"] for r in rr),
            "cases": sum(all(r["budget_hit"] for r in g) for g in groups),
            "strict": sum(r["strict_budget_hit"] for r in rr),
            "coverage": statistics.mean(r["span_coverage_budget"] for r in rr),
            "pool_hits": sum(r["pool_hit"] for r in rr),
            "gains": sum(r["budget_hit"] and not baseline[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in rr),
            "losses": sum(not r["budget_hit"] and baseline[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in rr),
            "delta": ci.mean_delta, "ci": [ci.low, ci.high],
            "median_chunks": statistics.median(len(p["selected"]) for p in pp),
            "median_tokens": statistics.median(p["tokens"] for p in pp),
            "loss_reasons": dict(Counter(r["first_loss"] for r in rr)),
        }
    return summary


def write_report(summary, rows, manifest):
    lines = ["# Отбор норм с учётом бюджета · dev v5", "",
             "129 кейсов / 164 gold-вхождения. Top-5 статей и BM25-представители norm_id из v4; "
             "полный довод + claim, dense 8192. Исходные цитаты, ID и координаты неизменны. "
             "20 чанков / 3000 оценочных токенов: ceil(chars/3), не токенизатор генератора. "
             "Holdout и рабочий pipeline не использованы. Параметры небольшой сетки фиксированы "
             "до запуска; сравнение исследовательское на многократно использованном dev.", "",
             "## Методы", "",
             "- baseline: прежний RRF top-20, последовательно пропускать не помещающиеся чанки.",
             "- backfill_pool40: тот же порядок RRF, но продолжать заполнение до глубины 40; контроль изменения глубины без штрафа.",
             "- old_dense_reserve: контроль v4 — вставить до трёх dense top-10 после первых десяти RRF.",
             "- safe_dense_fill: сохранить весь baseline pack; добавить до трёх dense top-10 только в свободные слоты и токены.",
             "- length: сортировать пул по raw_RRF / cost^alpha, последовательно брать помещающиеся чанки до 20.",
             "- knapsack: точный максимум суммы raw_RRF при обоих ограничениях; head10 защищает первые десять RRF.",
             "- pool20 сохраняет прежний набор кандидатов; pool40 расширяет поиск до RRF top-40. "
             "Safe dense использует объединение RRF top-20 и dense top-10. «В пуле» — доступность gold, а не попадание в ответ.",
             "- raw_RRF = 1/(30+dense_rank) + 1/(30+BM25_rank); ранги до фильтрации представителей, как в baseline.", "",
             "## Результаты", "",
             "| Метод | В пуле | Нормы /164 | Все нормы /129 | Строгий ID | Покрытие | + / − | Медиана чанков / токенов | Δ Recall кейса, 95% ДИ |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for method, s in summary.items():
        lines.append(f"| {method} | {s['pool_hits']} | {s['norms']} | {s['cases']} | {s['strict']} | "
                     f"{s['coverage']:.3f} | +{s['gains']}/−{s['losses']} | {s['median_chunks']} / {s['median_tokens']} | "
                     f"{s['delta']:+.3f} [{s['ci'][0]:+.3f}; {s['ci'][1]:+.3f}] |")
    base = {(r["case_id"], r["gold_norm_id"]): r for r in rows if r["method"] == "baseline"}
    lines += ["", "## Интерпретация", "",
              "Расширение пула и изменение отбора действуют вместе: обычный добор из top-40 "
              f"даёт {summary['backfill_pool40']['norms']} нормы, штраф внутри прежнего top-20 — "
              f"{summary['length_0.25_pool20']['norms']}, а штраф 0.25 внутри top-40 — "
              f"{summary['length_0.25_pool40']['norms']}. Одного расширения недостаточно, "
              "поскольку прежний порядок расходует почти весь бюджет до кандидатов ниже top-20.", "",
              "Осторожный кандидат для следующей независимой проверки — alpha=0.25, pool40: "
              "меньше потерянных baseline-попаданий, чем у alpha=0.5. Это компромисс, выбранный "
              "после анализа dev, а не подтверждённая оптимальная настройка. Никакой вариант пока не внедрён.", ""]
    for method in ("length_0.25_pool40", "length_0.5_pool40"):
        rr = [r for r in rows if r["method"] == method]
        gains = [r for r in rr if r["budget_hit"] and not base[r["case_id"], r["gold_norm_id"]]["budget_hit"]]
        losses = [r for r in rr if not r["budget_hit"] and base[r["case_id"], r["gold_norm_id"]]["budget_hit"]]
        lines += [f"- {method}: из {len(gains)} новых попаданий "
                  f"{sum(r['baseline_rank'] > 20 for r in gains)} ранее стояли ниже top-20, "
                  f"остальные {sum(r['baseline_rank'] <= 20 for r in gains)} не помещались в бюджет. "
                  f"Выигрыши в {len({r['case_group_id'] for r in gains})} группах кейсов. "
                  f"Ранги потерянных норм в baseline: {sorted(r['baseline_rank'] for r in losses)}."]
    lines += ["", "У обоих штрафов п. 1 ч. 2 ст. 42 получает семь новых попаданий: 19/32 вместо 12/32. "
              "Штраф 0.5 дополнительно вытесняет некоторые нормы с исходных позиций 3 и 9. "
              "Строгий ID и покрытие текста в среднем растут, но это не доказывает полноту каждой цитаты.", "",
              "## Парные контроли", "",
              "| Сравнение | Δ Recall кейса | 95% ДИ |", "|---|---:|---|"]
    for reference, method in (("backfill_pool40", "length_0.25_pool40"),
                              ("length_0.25_pool40", "length_0.5_pool40")):
        groups = defaultdict(list)
        for r in rows:
            if r["method"] in {reference, method}:
                groups[r["case_id"], r["method"]].append(r)
        ids = sorted({cid for cid, _ in groups})
        ci = e.paired_group_bootstrap(
            [statistics.mean(r["budget_hit"] for r in groups[cid, reference]) for cid in ids],
            [statistics.mean(r["budget_hit"] for r in groups[cid, method]) for cid in ids],
            [groups[cid, method][0]["case_group_id"] for cid in ids], samples=2000)
        lines.append(f"| {method} − {reference} | {ci.mean_delta:+.3f} | [{ci.low:+.3f}; {ci.high:+.3f}] |")
    lines += ["", "## Изменившиеся попадания по нормам", "",
              "| Метод | Gold-норма | Вернулось | Потерялось |",
              "|---|---|---:|---:|"]
    changes = defaultdict(lambda: [0, 0])
    for r in rows:
        old = base[r["case_id"], r["gold_norm_id"]]["budget_hit"]
        if old != r["budget_hit"]:
            changes[r["method"], r["gold_norm_id"]][0 if r["budget_hit"] else 1] += 1
    for (method, nid), (gain, loss) in sorted(changes.items()):
        lines.append(f"| {method} | {nid.split(':art.')[1]} | {gain} | {loss} |")
    lines += ["", "## Проверки и воспроизведение", "",
              "Baseline pack, иерархические попадания, строгие ID и покрытие сверены покейсово с v4. "
              "Все 12 методов соблюдают лимиты и выбирают только уникальные чанки из своего пула. "
              "ДИ: парный bootstrap по case_group_id, 2000 повторов; без поправки на множественные сравнения.", "",
              "```bash", "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_budget_v5",
              ".venv/bin/python -m pytest -q tests/test_norm_budget_v5.py", "```", "",
              "Trace и полные цитаты: `data/analysis/norm_budget_v5/{rows,packs}.jsonl` (gitignored). "
              "Хеши корпуса, запросов, рейтинга статей, исходного trace, эмбеддингов и скрипта — в `meta.json`.", "",
              f"SHA rows: `{manifest['rows_sha256']}`.",
              f"SHA packs: `{manifest['packs_sha256']}`.", ""]
    REPORT.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
