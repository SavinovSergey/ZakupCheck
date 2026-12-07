"""Frozen dev study: candidate unions, norm-level fusion and fragment proposals.

Every method uses raw BM25 b=.75, the same full-query BM25 quote per norm,
cost^.25 final selection and 20/3000 output limits. No new embedding calls.
"""
from collections import defaultdict
from pathlib import Path
import json
import math
import statistics

import numpy as np

from scripts import eval_norm_bm25_length_v6 as v6
from index.dense import cache_paths

e = v6.e
OUT = e.inputs.ANALYSIS / "norm_candidate_pools_v7"
REPORT = e.inputs.ROOT / "evals/reports/norm_candidate_pools_v7.md"
PROTOCOL = {
    "articles": 5, "bm25_b": .75, "bm25_k1": 1.5, "rrf_k": 30,
    "rrf_pool": 40, "union_channel_top": 20, "fragment_top_per_view": 5,
    "query_views": "full + cached covering argument fragments; no separate claim channel",
    "fragment_role": "candidate proposals only; no fragment contribution to final scores",
    "norm_aggregation": "max channel score across windows of each exact norm_id before ranking",
    "quote_selector": "fixed full-query BM25 representative for each norm_id",
    "multi_norm_quote_score": "max, never sum, of represented norm scores",
    "final_score": "full_query_rrf / max(1, ceil(len(original_text)/3))^0.25",
    "max_chunks": 20, "budget": 3000,
    "controls": "per-case equal number of unique quote candidates from deeper same-scorer RRF",
    "study": "fixed exploratory dev design; no holdout or production changes",
    "post_hoc_b1": "after observing chunk_union=96: compare b1_base, b1_union and equal-depth b1 control",
}


def rrf_scores(orders):
    scores = defaultdict(float)
    for order in orders:
        assert len(order) == len(set(order))
        for rank, item in enumerate(order, 1):
            scores[item] += 1 / (30 + rank)
    return dict(scores)


def ranked(scores):
    return sorted(scores, key=lambda i: (-scores[i], i))


def representatives(chunks, indices, lexical, articles):
    result = {}
    for i in e.norm.ranked_indices(lexical, indices):
        for nid in chunks[i].norm_ids:
            if e.article_key(nid) in articles:
                result.setdefault(nid, i)
    return result


def norm_scores(chunks, indices, dense, lexical, reps):
    """Score unique norms first, then project scores to fixed quote candidates."""
    channel_maxima = []
    for channel in (dense, lexical):
        maxima = {}
        for i in indices:
            for nid in chunks[i].norm_ids:
                if nid in reps:
                    maxima[nid] = max(maxima.get(nid, -math.inf), float(channel[i]))
        assert set(maxima) == set(reps)
        channel_maxima.append(maxima)
    channels = [ranked(values) for values in channel_maxima]
    norms = rrf_scores(channels)
    quote_scores = {}
    for nid, score in norms.items():
        i = reps[nid]
        quote_scores[i] = max(quote_scores.get(i, -math.inf), score)
    # One physical quote may represent several norm IDs. Count it once.
    quote_channels = [list(dict.fromkeys(reps[nid] for nid in order)) for order in channels]
    return quote_scores, quote_channels


def pools(order, channels, fragment_orders):
    base = order[:40]
    union = set(base).union(*(set(channel[:20]) for channel in channels))
    fragments = set(base).union(*(set(fragment[:5]) for fragment in fragment_orders))
    combined = union | fragments
    result = {"base": base}
    for name, candidates in (("union", union), ("fragments", fragments), ("combined", combined)):
        # Preserve the full-query order: fragments cannot vote on the final ranking.
        selected = [i for i in order if i in candidates]
        assert set(selected) == candidates
        result[name] = selected
        result[name + "_depth"] = order[:len(selected)]
    return result


def select(pool, full_scores, costs):
    order = sorted(pool, key=lambda i: (-full_scores[i] / costs[i] ** .25, i))
    return v6.b5.greedy(order, costs)


def main():
    baseline = json.loads(v6.BASELINE.read_text())
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    assert hashes == baseline["input_sha256"]
    assert e.norm.sha256(v6.b5.OUT / "rows.jsonl") == baseline["source_rows_sha256"]
    assert e.norm.sha256(v6.b5.OUT / "packs.jsonl") == baseline["source_packs_sha256"]
    v5_meta = json.loads((v6.b5.OUT / "meta.json").read_text())
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    old_rows = {(r["case_id"], r["gold_norm_id"]): r
                for r in e.norm.read_jsonl(v6.b5.OUT / "rows.jsonl")
                if r["method"] == baseline["source_method"]}
    old_packs = {r["case_id"]: r for r in e.norm.read_jsonl(v6.b5.OUT / "packs.jsonl")
                 if r["method"] == baseline["source_method"]}
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    bm25_b1 = e.BM25Okapi([e.tokenize(c.text) or ["_empty"] for c in chunks],
                          k1=1.5, b=1., epsilon=.25)
    v6_meta = json.loads((v6.OUT / "meta.json").read_text())
    assert e.norm.sha256(v6.OUT / "packs.jsonl") == v6_meta["packs_sha256"]
    b1_reference = {r["case_id"]: r for r in e.norm.read_jsonl(v6.OUT / "packs.jsonl")
                    if r["method"] == "b1_final0.25"}
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, c in enumerate(chunks):
        for article in {e.article_key(nid) for nid in c.norm_ids}:
            by_article[article].append(i)
    primary = {cid for cid, c in cases.items()
               if e.norm.gold_cohort(e.norm.resolved_gold_units(c, units)) == "all_specific"}
    assert len(primary) == 129
    queries = {q["case_id"]: q for q in queries}
    rows, packs, view_trace, vector_hashes = [], [], [], {}
    for number, cid in enumerate(sorted(primary), 1):
        path = e.DIR / f"case_{cid}.json"
        assert e.norm.sha256(path) == v4_meta["case_sha256"][path.name]
        views = json.loads(path.read_text())["query_views"]
        texts = views["full"] + views["fragments"]
        vectors = []
        for j, text in enumerate(texts):
            vp = e.DIR / "embeddings" / (e.digest([
                v4_meta["manifest"]["inputs"]["model"], 8192, e.DENSE_QUERY_PREFIX, text]) + ".npy")
            digest = e.norm.sha256(vp)
            if j < len(views["full"]):
                assert digest == v5_meta["query_vectors_sha256"][vp.name]
            vector_hashes[vp.name] = digest
            vectors.append(np.load(vp, allow_pickle=False))
        vectors = np.stack(vectors)
        assert np.all(np.isfinite(vectors)) and vectors.shape[1] == raw.shape[1]
        dense_views = raw @ e.normalize(vectors).T
        nf = len(views["full"])
        dense = dense_views[:, :nf].max(axis=1)
        lexical = bm25.get_scores(e.tokenize(queries[cid]["blind_query"]))
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        reps = representatives(chunks, indices, lexical, articles)
        quote_set = set(reps.values())
        stages, _ = e.stage_rankings(chunks, indices, articles, by_article, lexical, dense)
        assert quote_set == set(stages["bm25", "rrf"])
        global_channels = [e.norm.ranked_indices(values, indices) for values in (dense, lexical)]
        all_scores = rrf_scores(global_channels)
        chunk_scores = {i: all_scores[i] for i in quote_set}
        chunk_channels = [[i for i in channel if i in quote_set] for channel in global_channels]
        unique_scores, unique_channels = norm_scores(chunks, indices, dense, lexical, reps)
        scores_by_mode = {"chunk": chunk_scores, "norm": unique_scores}
        channels_by_mode = {"chunk": chunk_channels, "norm": unique_channels}
        fragment_orders = {"chunk": [], "norm": []}
        for j, text in enumerate(views["fragments"], nf):
            ls = bm25.get_scores(e.tokenize(text))
            ds = dense_views[:, j]
            chunk_rrf = rrf_scores([e.norm.ranked_indices(values, indices) for values in (ds, ls)])
            fragment_orders["chunk"].append([i for i in ranked(chunk_rrf) if i in quote_set])
            norm_rrf, _ = norm_scores(chunks, indices, ds, ls, reps)
            fragment_orders["norm"].append(ranked(norm_rrf))
        variants = {}
        for mode, scores in scores_by_mode.items():
            order = ranked(scores)
            if mode == "chunk":
                assert order == stages["bm25", "rrf"]
            for name, pool in pools(order, channels_by_mode[mode], fragment_orders[mode]).items():
                method = "baseline" if (mode, name) == ("chunk", "base") else f"{mode}_{name}"
                variants[method] = (pool, select(pool, scores, costs), order)
        # Post-hoc follow-up to the union gain. Fixed original b=.75 quotes;
        # b=1 changes global lexical scores only, exactly as in v6.
        lexical_b1 = bm25_b1.get_scores(e.tokenize(queries[cid]["blind_query"]))
        b1_channels = [global_channels[0], e.norm.ranked_indices(lexical_b1, indices)]
        b1_all_scores = rrf_scores(b1_channels)
        b1_scores = {i: b1_all_scores[i] for i in quote_set}
        b1_order = ranked(b1_scores)
        b1_quote_channels = [[i for i in channel if i in quote_set] for channel in b1_channels]
        b1_pools = pools(b1_order, b1_quote_channels, [])
        for name in ("base", "union", "union_depth"):
            pool = b1_pools[name]
            variants["b1_" + name] = (pool, select(pool, b1_scores, costs), b1_order)
        assert [chunks[i].chunk_id for i in variants["b1_base"][0]] == b1_reference[cid]["pool"]
        assert [chunks[i].chunk_id for i in variants["b1_base"][1]] == b1_reference[cid]["selected"]
        view_trace.append({"case_id": cid, "source_case_sha256": e.norm.sha256(path),
                           "fragment_spans": views["spans"],
                           "proposals": {mode: [[chunks[i].chunk_id for i in order[:5]] for order in orders]
                                         for mode, orders in fragment_orders.items()}})
        # Gold is evaluation-only, after all variants have been selected.
        golds = e.norm.resolved_gold_units(cases[cid], units)
        # Cache matching IDs once per gold to avoid repeated hierarchy walks.
        matching = {g.norm_id: {i for i in indices if e.norm.is_match(g, chunks[i], units)} for g in golds}
        for method, (pool, selected, order) in variants.items():
            assert len(pool) == len(set(pool)) and set(pool) <= quote_set
            assert len(selected) == len(set(selected)) <= 20 and set(selected) <= set(pool)
            assert sum(costs[i] for i in selected) <= 3000
            if method == "baseline":
                assert [chunks[i].chunk_id for i in pool] == old_packs[cid]["pool"]
                assert [chunks[i].chunk_id for i in selected] == old_packs[cid]["selected"]
            packs.append({"case_id": cid, "method": method,
                          "pool": [chunks[i].chunk_id for i in pool],
                          "selected": [chunks[i].chunk_id for i in selected],
                          "tokens": sum(costs[i] for i in selected)})
            packed = [chunks[i] for i in selected]
            for gold in golds:
                matches = matching[gold.norm_id]
                hit, pool_hit = bool(matches.intersection(selected)), bool(matches.intersection(pool))
                strict = any(gold.norm_id in c.norm_ids for c in packed)
                coverage = e.norm.covered_fraction(packed, (gold.char_start, gold.char_end))
                if e.article_key(gold.norm_id) not in articles:
                    loss = "article_top5_miss"
                elif hit:
                    loss = "found"
                elif not pool_hit:
                    loss = "candidate_pool_miss"
                else:
                    loss = "budget_selection_miss"
                if method == "baseline":
                    old = old_rows[cid, gold.norm_id]
                    assert (hit, pool_hit, strict, coverage, loss) == (
                        old["budget_hit"], old["pool_hit"], old["strict_budget_hit"],
                        old["span_coverage_budget"], old["first_loss"])
                rows.append({"case_id": cid, "case_group_id": cases[cid]["case_group_id"],
                             "method": method, "gold_norm_id": gold.norm_id,
                             "budget_hit": hit, "pool_hit": pool_hit, "strict_budget_hit": strict,
                             "span_coverage_budget": coverage, "first_loss": loss,
                             "full_query_rank": next((r for r, i in enumerate(order, 1) if i in matches), None),
                             "matches": [{"id": chunks[i].chunk_id, "text": chunks[i].text}
                                         for i in selected if i in matches]})
        if number % 20 == 0:
            print(f"evaluated {number}/129", flush=True)
    OUT.mkdir(exist_ok=True)
    for name, data in (("rows", rows), ("packs", packs), ("fragment_proposals", view_trace)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    summary = v6.summarize(rows, packs)
    for method, metrics in summary.items():
        counts = [len(p["pool"]) for p in packs if p["method"] == method]
        metrics["pool_size"] = {"min": min(counts), "median": statistics.median(counts), "max": max(counts)}
    assert all(summary["baseline"][key] == baseline["expected"][key]
               for key in ("norms", "cases", "strict", "coverage", "pool_hits"))
    metadata = {"protocol": PROTOCOL, "inputs": hashes, "summary": summary,
                "baseline_sha256": e.norm.sha256(v6.BASELINE),
                "source_v5_meta_sha256": e.norm.sha256(v6.b5.OUT / "meta.json"),
                "source_v4_meta_sha256": e.norm.sha256(e.DIR / "results.meta.json"),
                "source_v6_meta_sha256": e.norm.sha256(v6.OUT / "meta.json"),
                "vector_sha256": vector_hashes,
                "code_sha256": {str(p.relative_to(e.inputs.ROOT)): e.norm.sha256(p) for p in
                                (Path(__file__), Path(v6.__file__), Path(v6.b5.__file__), Path(e.__file__))},
                "trace_sha256": {name: e.norm.sha256(OUT / f"{name}.jsonl")
                                 for name in ("rows", "packs", "fragment_proposals")}}
    (OUT / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    report(rows, metadata)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def report(rows, metadata):
    lines = ["# Пулы кандидатов, RRF по нормам и фрагменты · dev v7", "",
             "129 dev-кейсов / 164 gold-вхождения. База: 95/164, 65/129 полностью покрытых кейсов. "
             "Top-5 статей, полный запрос (довод + claim), dense 8192, BM25 b=0.75 в основных 14 вариантах, m700, "
             "финальный score / cost^0.25, максимум 20 чанков / 3000 оценочных токенов неизменны. "
             "Стоимость = max(1, ceil(chars/3)); это прежняя диагностическая оценка без overhead генератора. "
             "Holdout, генератор и рабочий pipeline не использованы.", "",
             "## Методы", "",
             "- chunk: прежний RRF среди всех чанков выбранных статей, затем фильтр до фиксированных "
             "BM25-представителей норм. base — top-40; baseline = chunk_base.",
             "- norm: максимум BM25 и максимум dense по всем окнам каждого точного norm_id; "
             "два рейтинга уникальных norm_id → RRF. Выбранная цитата остаётся прежней BM25. "
             "Если цитата представляет несколько ID, её score — максимум score этих ID, не сумма. "
             "После отображения норм в цитаты берутся 40 уникальных кандидатов.",
             "- union: base top-40 ∪ dense top-20 ∪ BM25 top-20 в соответствующем пространстве ранжирования.",
             "- fragments: base top-40 ∪ первые пять кандидатов RRF каждого дословного фрагмента довода. "
             "Все покрывающие довод фрагменты из v4 доступны, отдельный claim-канал не добавляется. "
             "Фрагменты не меняют финальные scores: используется только полный запрос.",
             "- combined: объединение union и fragments. Повторные предложения одной цитаты не дают дополнительных голосов.",
             "- *_depth: первые N кандидатов полного RRF того же scorer, где N равно размеру "
             "соответствующего расширенного пула в этом кейсе. Контроль размера сравнивает равное число уникальных цитат.", "",
             "## Результаты", "",
             "| Метод | Размер пула min/median/max | Нормы в пуле | Нормы /164 | Все нормы /129 | Строгий ID | Покрытие | + / − | Δ Recall кейса, 95% ДИ |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for method, s in metadata["summary"].items():
        if method.startswith("b1_"):
            continue
        n = s["pool_size"]
        lines.append(f"| {method} | {n['min']}/{n['median']}/{n['max']} | {s['pool_hits']} | {s['norms']} | "
                     f"{s['cases']} | {s['strict']} | {s['coverage']:.3f} | +{s['gains']}/−{s['losses']} | "
                     f"{s['delta']:+.3f} [{s['ci'][0]:+.3f}; {s['ci'][1]:+.3f}] |")
    lines += ["", "## Контроль глубины", "",
              "| Расширенный пул − RRF той же глубины | Δ Recall кейса | 95% ДИ |",
              "|---|---:|---|"]
    for mode in ("chunk", "norm"):
        for name in ("union", "fragments", "combined"):
            method = mode + "_" + name
            s = v6.comparison(rows, method + "_depth", method)
            lines.append(f"| {method} | {s['delta']:+.3f} | [{s['ci'][0]:+.3f}; {s['ci'][1]:+.3f}] |")
    lines += ["", "## Дополнительная проверка b=1 после просмотра основных результатов", "",
              "После результата chunk_union=96/164 добавлены три контрольных варианта с глобальным "
              "BM25 b=1. Цитаты остаются выбранными исходным b=0.75. Это последующая проверка сочетания "
              "двух ранее успешных изменений, а не часть исходных 14 вариантов.", "",
              "| Метод | Нормы в пуле | Нормы /164 | Все нормы /129 | Строгий ID | Покрытие | + / − к 95 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for method in ("b1_base", "b1_union", "b1_union_depth"):
        s = metadata["summary"][method]
        lines.append(f"| {method} | {s['pool_hits']} | {s['norms']} | {s['cases']} | {s['strict']} | "
                     f"{s['coverage']:.3f} | +{s['gains']}/−{s['losses']} |")
    for reference in ("b1_base", "b1_union_depth"):
        s = v6.comparison(rows, reference, "b1_union")
        lines += ["", f"b1_union − {reference}: Δ Recall кейса {s['delta']:+.3f}, "
                  f"95% ДИ [{s['ci'][0]:+.3f}; {s['ci'][1]:+.3f}]."]
    base = {(r["case_id"], r["gold_norm_id"]): r for r in rows if r["method"] == "baseline"}
    changes = defaultdict(lambda: [0, 0])
    for r in rows:
        old = base[r["case_id"], r["gold_norm_id"]]["budget_hit"]
        if old != r["budget_hit"]:
            changes[r["method"], r["gold_norm_id"]][0 if r["budget_hit"] else 1] += 1
    lines += ["", "## Изменившиеся попадания", "", "| Метод | Норма | Вернулось | Потерялось |", "|---|---|---:|---:|"]
    for (method, nid), (g, l) in sorted(changes.items()):
        lines.append(f"| {method} | {nid.split(':art.')[1]} | {g} | {l} |")
    lines += ["", "## Проверки и воспроизведение", "",
              "Все 14 основных и 3 дополнительных варианта посчитаны на одинаковых 129 ID. "
              "b1_base воспроизводит пулы и выбранные чанки v6 b1_final0.25. Baseline воспроизведён покейсово: "
              "пулы, выбранные чанки, иерархические/строгие попадания, покрытие и причины потери. "
              "Проверены хеши входов, исходного trace и full-query dense-кеша. Фрагментные эмбеддинги "
              "переиспользованы по model/text/prefix/window ключам; их хеши сохранены. "
              "ДИ: парный bootstrap по case_group_id, 2000 повторов, без поправки на множественные сравнения. "
              "Исследовательское сравнение на многократно использованном dev.", "",
              "```bash", "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_candidate_pools_v7",
              ".venv/bin/python -m pytest -q tests/test_norm_candidate_pools_v7.py", "```", "",
              "Пулы, выбранные цитаты, предложения каждого фрагмента и покейсовая оценка: "
              "`data/analysis/norm_candidate_pools_v7/` (gitignored). В `meta.json` — параметры, "
              "хеши корпуса, запросов, рейтинга статей, эмбеддингов и кода.", ""]
    lines += [f"SHA {name}: `{digest}`.\n" for name, digest in metadata["trace_sha256"].items()]
    REPORT.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
