"""Post-hoc causal controls: separate fragment and claim contributions using v4 caches.

No additional model calls or gold-dependent query selection. Same representatives,
article top-5, quotes and 20/3000 budget as the preregistered v4 baseline.
"""

from collections import Counter, defaultdict
import json
import statistics

import numpy as np

from scripts import eval_norm_search_ablation_v4 as e
from index.dense import cache_paths


def main():
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    query_by_id = {q["case_id"]: q for q in queries}
    source_meta = json.loads((e.DIR / "results.meta.json").read_text())
    manifest = source_meta["manifest"]
    assert all(manifest["inputs"][k] == v for k, v in hashes.items())
    model_hash = manifest["inputs"]["model"]

    def vectors(texts, prefix):
        return e.normalize(np.stack([np.load(e.DIR / "embeddings" /
                (e.digest([model_hash, 8192, prefix, text]) + ".npy"), allow_pickle=False)
                for text in texts]))

    raw_vectors = e.normalize(np.load(cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)[0]))
    context_texts = [e.structural_text(c, units) for c in chunks]
    context_vectors = vectors(context_texts, "")
    bm25 = e.Bm25Index(chunks)._bm25
    ctx_bm25 = e.BM25Okapi([e.tokenize(t) for t in context_texts])
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for article in {e.article_key(nid) for nid in chunk.norm_ids}:
            by_article[article].append(i)
    rows, channel_diagnostics = [], []
    for path in sorted(e.DIR.glob("case_*.json")):
        assert e.norm.sha256(path) == source_meta["case_sha256"][path.name]
        saved = json.loads(path.read_text())
        case_id = saved["case_id"]
        views = saved["query_views"]
        texts = views["full"] + views["claim"] + views["fragments"]
        nf, nc = len(views["full"]), len(views["claim"])
        vec = vectors(texts, e.DENSE_QUERY_PREFIX)
        ds = raw_vectors @ vec.T
        dense_full = ds[:, :nf].max(axis=1)
        full_query = query_by_id[case_id]["blind_query"]
        lexical = bm25.get_scores(e.tokenize(full_query))
        articles = article_rankings[case_id][:5]
        indices = sorted({i for a in articles for i in by_article.get(a, [])})
        stages, _ = e.stage_rankings(chunks, indices, articles, by_article, lexical, dense_full)
        pool = set(stages["bm25", "rrf"])

        def rank(ls, ds):
            return [i for i in e.norm.fuse_indices(e.norm.ranked_indices(ds, indices),
                    e.norm.ranked_indices(ls, indices)) if i in pool]

        orders = [rank(bm25.get_scores(e.tokenize(t)), ds[:, j]) for j, t in enumerate(texts) if j >= nf]
        claims, fragments = orders[:nc], orders[nc:]
        full = stages["bm25", "rrf"]
        context_dense = (context_vectors @ vec[:, :].T)[:, :nf].max(axis=1)
        context_lexical = ctx_bm25.get_scores(e.tokenize(full_query))
        channels = {"full": full, "raw_dense": stages["bm25", "dense"],
                    "raw_bm25": stages["bm25", "bm25"],
                    "context": rank(context_lexical, context_dense),
                    "context_dense": [i for i in e.norm.ranked_indices(context_dense, indices) if i in pool],
                    "context_bm25": [i for i in e.norm.ranked_indices(context_lexical, indices) if i in pool]}
        variants = {"baseline": full,
                    "full_plus_fragments": e.family_merge(full, [], fragments),
                    "full_plus_claim": e.family_merge(full, claims, [])}
        old = {r["gold_norm_id"]: r for r in saved["rows"] if r["method"] == "baseline"}
        golds = e.norm.resolved_gold_units(cases[case_id], units)
        for method, order in variants.items():
            ranked = [chunks[i] for i in order]
            pack = e.norm.budget_pack(ranked)
            for gold in golds:
                article = e.article_key(gold.norm_id)
                article_rank = articles.index(article) + 1 if article in articles else None
                diag = e.norm.diagnose(gold, article_rank, [chunks[i] for i in by_article[article]],
                                       ranked, units, article_cutoff=5)
                if method == "baseline":
                    assert all(diag[k] == old[gold.norm_id][k] for k in ("hierarchy_rank", "budget_hit", "strict_id_rank", "span_coverage_budget"))
                rows.append({"case_id": case_id, "case_group_id": cases[case_id]["case_group_id"],
                             "method": method, "gold_norm_id": gold.norm_id,
                             "strict_budget_hit": any(gold.norm_id in c.norm_ids for c in pack), **diag})
        for gold in golds:
            def position(order):
                return next((r for r, i in enumerate(order, 1) if e.norm.is_match(gold, chunks[i], units)), None)
            rank_by_channel = {k: position(order) for k, order in channels.items()}
            rank_by_channel["claim_best"] = min((r for order in claims if (r := position(order)) is not None), default=None)
            rank_by_channel["fragment_best"] = min((r for order in fragments if (r := position(order)) is not None), default=None)
            channel_diagnostics.append({"case_id": case_id, "gold_norm_id": gold.norm_id, **rank_by_channel})
    assert len(rows) == 164 * 3 and len(channel_diagnostics) == 164
    base = {(r["case_id"], r["gold_norm_id"]): r for r in rows if r["method"] == "baseline"}
    summary = {}
    for method in ("baseline", "full_plus_fragments", "full_plus_claim"):
        rr = [r for r in rows if r["method"] == method]
        by_case = defaultdict(list)
        for r in rr:
            by_case[r["case_id"]].append(r)
        ids = sorted(by_case)
        ci = e.paired_group_bootstrap(
            [statistics.mean(base[i, r["gold_norm_id"]]["budget_hit"] for r in by_case[i]) for i in ids],
            [statistics.mean(r["budget_hit"] for r in by_case[i]) for i in ids],
            [cases[i]["case_group_id"] for i in ids], samples=2000)
        summary[method] = {
            "norms": sum(r["budget_hit"] for r in rr), "at20": sum(r["top_k_hit"]["20"] for r in rr),
            "all_cases": sum(all(r["budget_hit"] for r in group) for group in by_case.values()),
            "strict": sum(r["strict_budget_hit"] for r in rr),
            "coverage": statistics.mean(r["span_coverage_budget"] for r in rr),
            "gain": sum(r["budget_hit"] and not base[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in rr),
            "loss": sum(not r["budget_hit"] and base[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in rr),
            "losses": dict(Counter(r["first_loss"] for r in rr)),
            "delta": ci.mean_delta, "ci_lower": ci.low, "ci_upper": ci.high,
        }
    output = e.DIR / "query_channel_controls.jsonl"
    output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (e.DIR / "channel_ranks.json").write_text(json.dumps(channel_diagnostics, ensure_ascii=False, indent=2) + "\n")
    meta = {"stage": "post_hoc_diagnostic", "summary": summary, "input_manifest": manifest,
            "source_trace_sha256": source_meta["trace_sha256"], "trace_sha256": e.norm.sha256(output)}
    (e.DIR / "query_channel_controls.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Отдельный вклад фрагментов и claim · диагностический контроль v4", "",
             "Дополнительная абляция после основного v4: разделяет два одновременно добавленных "
             "семейства запросов. Использованы сохранённые эмбеддинги, одинаковые top-5 статей, "
             "представители norm_id и бюджет 20/3000. Gold используется только для оценки; "
             "129 dev-кейсов / 164 нормы. Эта проверка не была включена в исходные 16 комбинаций.", "",
             "| Запросы | Нормы @20 | Нормы в бюджете | Все нормы кейса | Строгий ID | Покрытие | + / − | Δ Recall кейса, 95% ДИ |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for method, s in summary.items():
        lines.append(f"| {method} | {s['at20']} | {s['norms']} | {s['all_cases']} | {s['strict']} | "
                     f"{s['coverage']:.3f} | +{s['gain']}/−{s['loss']} | {s['delta']:+.3f} [{s['ci_lower']:+.3f}; {s['ci_upper']:+.3f}] |")
    lines += ["", "Параметры RRF сохранены; веса двух оставшихся семейств равны. "
              "Фрагменты представлены максимумом reciprocal rank. Других параметров не подбирали.", "",
              "Повторить: `.venv/bin/python -m scripts.eval_norm_query_channels_v4`.", "",
              f"SHA результатов: `{meta['trace_sha256']}`.", ""]
    (e.inputs.ROOT / "evals/reports/norm_query_channels_v4.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
