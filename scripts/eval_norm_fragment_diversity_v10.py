"""Frozen dev experiment: cached argument-fragment candidates and diverse packing."""

import argparse
from collections import Counter, defaultdict
import json
import math
import statistics

import numpy as np

from scripts import eval_norm_lexical_overlap_v8 as v8
from scripts import eval_norm_ranking_metrics as metrics
from index.dense import cache_paths

e = v8.e
OUT = e.inputs.ANALYSIS / "norm_fragment_diversity_v10"
REPORT = e.inputs.ROOT / "evals/reports/norm_fragment_diversity_v10.md"
BASELINE = e.inputs.ROOT / "evals/baselines/exact_norm_dev_v8_idf_joint.json"
PROTOCOL = {
    "baseline": "v8 idf_joint_0.5 top-5, exact pool and selection replay",
    "fragment_proposals": "max norm-level RRF vote across cached argument fragments; dense and dense+BM25",
    "fragment_rrf_weight": .25, "fragment_new_quotes": 10,
    "diversity": "greedy score/cost^.25 minus lambda*max selected lexical Jaccard",
    "diversity_lambdas": [.1, .3], "max_chunks": 20, "budget": 3000,
    "split": "dev all-specific; no holdout or production change",
}


def fragment_quote_votes(chunks, indices, reps, dense_views, lexical_views=None):
    """Best fragment rank of each norm; fixed BM25 quote, no gold features."""
    norm_vote = defaultdict(float)
    for j in range(dense_views.shape[1]):
        channels = []
        for values in (dense_views[:, j],) if lexical_views is None else (
                dense_views[:, j], lexical_views[j]):
            maxima = {}
            for i in indices:
                for nid in chunks[i].norm_ids:
                    if nid in reps:
                        maxima[nid] = max(maxima.get(nid, -math.inf), float(values[i]))
            assert set(maxima) == set(reps)
            channels.append(v8.v7.ranked(maxima))
        scores = defaultdict(float)
        for ranking in channels:
            for rank, nid in enumerate(ranking, 1):
                scores[nid] += 1 / (30 + rank)
        for nid, score in scores.items():
            norm_vote[nid] = max(norm_vote[nid], score / len(channels))
    quote_vote = {i: 0. for i in set(reps.values())}
    for nid, score in norm_vote.items():
        i = reps[nid]
        quote_vote[i] = max(quote_vote[i], score)
    return quote_vote


def proposals(pool, votes, n=10):
    have = set(pool)
    return [i for i in sorted(votes, key=lambda i: (-votes[i], i))
            if votes[i] > 0 and i not in have][:n]


def diversify(pool, scores, costs, text_terms, strength):
    """Dynamic MMR selection over the same candidate pool and token budget."""
    best = max(scores[i] / costs[i] ** .25 for i in pool)
    available = set(pool)
    selected = []
    budget = 3000
    while available and len(selected) < 20:
        fitting = [i for i in available if costs[i] <= budget]
        if not fitting:
            break
        def rank(i):
            overlap = max((len(text_terms[i] & text_terms[j]) /
                           len(text_terms[i] | text_terms[j]) if text_terms[i] | text_terms[j]
                           else 0. for j in selected), default=0.)
            utility = (scores[i] / costs[i] ** .25) / best
            return (utility - strength * overlap, -i)
        chosen = max(fitting, key=rank)
        selected.append(chosen)
        available.remove(chosen)
        budget -= costs[chosen]
    return selected


def aggregate(rows):
    summary = metrics.summarize(rows)
    for method in summary:
        rr = [r for r in rows if r["method"] == method]
        summary[method]["pool_hier_found"] = sum(r["pool_hier_found"] for r in rr)
        summary[method]["mean_pool"] = statistics.mean(len(r["pool"]) for r in rr)
    return summary


def main():
    baseline = json.loads(BASELINE.read_text())
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    assert hashes == baseline["input_sha256"]
    assert e.norm.sha256(v8.OUT / "manifest.json") == baseline["source_manifest_sha256"]
    assert e.norm.sha256(v8.OUT / "cases.jsonl") == baseline["source_cases_sha256"]
    assert e.norm.sha256(v8.OUT / "summary.json") == baseline["source_summary_sha256"]
    assert e.norm.sha256(e.inputs.ROOT / "scripts/eval_norm_lexical_overlap_v8.py") == baseline["source_script_sha256"]
    previous = {r["case_id"]: r for r in e.norm.read_jsonl(v8.OUT / "cases.jsonl")
                if r["method"] == "idf_joint_0.5"}
    assert len(previous) == 129
    v5_meta = json.loads((v8.v7.v6.b5.OUT / "meta.json").read_text())
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    vocabulary, idf, common = v8.build_lexicon(units)
    text_terms = {i: v8.terms(c.text) - common for i, c in enumerate(chunks)}
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, c in enumerate(chunks):
        for a in {e.article_key(n) for n in c.norm_ids}:
            by_article[a].append(i)
    queries = {q["case_id"]: q for q in queries}
    primary = {cid for cid, c in cases.items()
               if e.norm.gold_cohort(e.norm.resolved_gold_units(c, units)) == "all_specific"}
    assert len(primary) == 129
    used_files = set()
    rows = []
    for number, cid in enumerate(sorted(primary), 1):
        saved_path = e.DIR / f"case_{cid}.json"
        assert e.norm.sha256(saved_path) == v4_meta["case_sha256"][saved_path.name]
        used_files.add(saved_path)
        views = json.loads(saved_path.read_text())["query_views"]
        def vectors_for(texts):
            vectors = []
            for query in texts:
                path = e.DIR / "embeddings" / (e.digest([
                    v4_meta["manifest"]["inputs"]["model"], 8192, e.DENSE_QUERY_PREFIX, query]) + ".npy")
                assert path.exists()
                used_files.add(path)
                vectors.append(np.load(path, allow_pickle=False))
            return e.normalize(np.stack(vectors))
        dense = (raw @ vectors_for(views["full"]).T).max(axis=1)
        fragment_dense = raw @ vectors_for(views["fragments"]).T
        lexical = bm25.get_scores(e.tokenize(queries[cid]["blind_query"]))
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        reps = v8.v7.representatives(chunks, indices, lexical, articles)
        base_scores = v8.norm_fusion(chunks, indices, dense, lexical, reps)
        base_order = v8.v7.ranked(base_scores)
        base_pool = base_order[:40]
        overlap = v8.overlap_scores(views["argument"], reps, vocabulary, idf, True)
        quote_overlap = {i: 0. for i in base_scores}
        for nid, i in reps.items():
            quote_overlap[i] = max(quote_overlap[i], overlap[nid])
        idf_add = proposals(base_pool, quote_overlap)
        pool = base_pool + idf_add
        scores = v8.add_overlap(base_scores, quote_overlap, .5)
        variants = {"frozen": (pool, scores, None)}
        fragment_lexical = [bm25.get_scores(e.tokenize(text)) for text in views["fragments"]]
        for channel, votes in (("dense", fragment_quote_votes(chunks, indices, reps, fragment_dense)),
                               ("rrf", fragment_quote_votes(chunks, indices, reps,
                                                            fragment_dense, fragment_lexical))):
            added = proposals(pool, votes)
            depth = pool + proposals(pool, scores, len(added))
            variant_scores = v8.add_overlap(scores, votes, .25)
            variants[channel + "_proposals"] = (pool + added, scores, None)
            variants[channel + "_proposals_depth"] = (depth, scores, None)
            if channel == "dense":
                variants["dense_proposals_mmr_0.1"] = (pool + added, scores, .1)
                variants["dense_proposals_depth_mmr_0.1"] = (depth, scores, .1)
            variants[channel + "_rerank"] = (pool, variant_scores, None)
            variants[channel + "_joint"] = (pool + added, variant_scores, None)
            variants[channel + "_depth"] = (depth, variant_scores, None)
        for strength in PROTOCOL["diversity_lambdas"]:
            variants[f"mmr_{strength:g}"] = (pool, scores, strength)
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for method, (candidate_pool, utility, strength) in variants.items():
            order, greedy = v8.order_and_pack(candidate_pool, utility, costs)
            selected = greedy if strength is None else diversify(candidate_pool, utility, costs, text_terms, strength)
            assert len(candidate_pool) == len(set(candidate_pool))
            assert len(selected) <= 20 and len(set(selected)) == len(selected)
            assert sum(costs[i] for i in selected) <= 3000
            if method == "frozen":
                assert [chunks[i].chunk_id for i in candidate_pool] == previous[cid]["pool"]
                assert [chunks[i].chunk_id for i in selected] == previous[cid]["selected"]
            norm_order = metrics.unique_norms(order, chunks)
            rows.append({"case_id": cid, "method": method,
                         "pool": [chunks[i].chunk_id for i in candidate_pool],
                         "selected": [chunks[i].chunk_id for i in selected],
                         "ranking": metrics.ranking_metrics(norm_order, golds, units),
                         "context": metrics.context_metrics(selected, chunks, golds, units),
                         "pool_hier_found": sum(any(e.norm.is_match(g, chunks[i], units)
                                                    for i in candidate_pool) for g in golds)})
        if number % 30 == 0:
            print(f"evaluated {number}/129", flush=True)
    summary = aggregate(rows)
    assert summary["frozen"] == json.loads((v8.OUT / "summary.json").read_text())["idf_joint_0.5"]
    OUT.mkdir(exist_ok=True)
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    sources = [e.inputs.ROOT / name for name in (
        "scripts/eval_norm_fragment_diversity_v10.py", "scripts/eval_norm_lexical_overlap_v8.py",
        "scripts/eval_norm_ranking_metrics.py", "scripts/eval_norm_candidate_pools_v7.py",
        "evals/baselines/exact_norm_dev_v8_idf_joint.json")]
    sources += [v8.OUT / "manifest.json", v8.OUT / "cases.jsonl", v8.OUT / "summary.json",
                v8.v7.v6.b5.OUT / "meta.json", e.DIR / "results.meta.json", raw_path]
    sources += sorted(used_files)
    manifest = {"protocol": PROTOCOL, "inputs": hashes, "cases": 129, "gold": 164,
                "methods": len(summary),
                "sources": {str(p.relative_to(e.inputs.ROOT)): e.norm.sha256(p) for p in sources},
                "outputs": {name: e.norm.sha256(OUT / name) for name in ("cases.jsonl", "summary.json")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_report(summary, rows)
    print(f"COMPLETE {len(summary)} methods")


def write_report(summary, rows):
    lines = ["# Поиск по фрагментам довода и разнообразие контекста · dev", "",
             "129 кейсов /164 точные нормы. База v8 воспроизведена покейсово до идентичных пула "
             "и контекста. Top-5 статей, m700, dense 8192, цитаты BM25 и бюджет 20/3000 фиксированы. "
             "Gold не участвует в выборе; holdout не используется.", "",
             "## Методы", "",
             "- `dense` и `rrf`: лучший ранг нормы среди сохранённых фрагментов полного довода "
             "(dense отдельно или dense+BM25). До десяти дополнительных цитат, отдельный голос 0.25, "
             "контроли только добавления, только перестановки и равного расширения вглубь исходной очереди.",
             "- `mmr`: тот же пул и те же оценки v8; при упаковке штраф за максимальную долю общих "
             "слов с уже выбранным чанком, с весом 0.1 или 0.3.", "",
             "## Результаты", "",
             "| Метод | Пул hier | Hit@10 | Recall@10 | NDCG@10 | Контекст hier | Контекст strict | Все нормы | Текст |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, s in summary.items():
        a = s["ranking"]["10"]
        c = s["context"]
        lines.append(f"| {method} | {s['pool_hier_found']}/164 | {a['hit']:.4f} | {a['recall']:.4f} | "
                     f"{a['ndcg']:.4f} | {c['hierarchy_found']}/164 | {c['strict_found']}/164 | "
                     f"{c['hierarchy_all']:.4f} | {c['coverage']:.4f} |")
    _, cases, _, chunks, units, _ = e.inputs.load_inputs()
    cmap = {c.chunk_id: c for c in chunks}
    by_case = {(r["case_id"], r["method"]): r for r in rows}
    cids = sorted({r["case_id"] for r in rows})
    lines += ["", "## Изменения относительно базы", "",
              "| Метод | Новых норм | Потеряно норм |", "|---|---:|---:|"]
    for method in summary:
        if method == "frozen":
            continue
        gain = loss = 0
        for cid in cids:
            old = [cmap[i] for i in by_case[cid, "frozen"]["selected"]]
            new = [cmap[i] for i in by_case[cid, method]["selected"]]
            for gold in e.norm.resolved_gold_units(cases[cid], units):
                was = any(e.norm.is_match(gold, c, units) for c in old)
                now = any(e.norm.is_match(gold, c, units) for c in new)
                gain += now and not was
                loss += was and not now
        lines.append(f"| {method} | {gain} | {loss} |")
    def found(method):
        return summary[method]["context"]["hierarchy_found"]
    lines += ["", "## Вывод", "",
              f"Пул с dense-фрагментами повышает доступность норм с 119 до "
              f"{summary['dense_proposals']['pool_hier_found']}/164, "
              f"но простое добавление цитат даёт {found('dense_proposals')}/164 в контексте. "
              f"Контроль такой же глубины исходного рейтинга даёт "
              f"{found('dense_proposals_depth')}/164. "
              "Отдельный голос фрагментов улучшает некоторые метрики @10, но может вытеснять "
              "нужные нормы при прежнем бюджете.", "",
              f"Диверсификация с весами 0.1 и 0.3 даёт соответственно "
              f"{found('mmr_0.1')} и {found('mmr_0.3')}/164. "
              "Это согласуется с диагностикой: пропущенные нормы из пула не были заметно "
              "более похожи на выбранные цитаты, чем найденные нормы.", "",
              f"Сочетание dense-кандидатов и слабого штрафа даёт "
              f"{found('dense_proposals_mmr_0.1')}/164, при равноглубоком контроле "
              f"{found('dense_proposals_depth_mmr_0.1')}/164. "
              "Это разведочное сравнение на том же dev; основание менять зафиксированную базу "
              "потребует отдельной проверки устойчивости.", ""]
    lines += ["", "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_fragment_diversity_v10",
              ".venv/bin/python -m scripts.eval_norm_fragment_diversity_v10 --report-only", "```", "",
              "В `data/analysis/norm_fragment_diversity_v10/` сохранены покейсовые результаты "
              "и SHA-256 исходных данных, кешей, кода и результатов.", ""]
    REPORT.write_text("\n".join(lines))


def replay():
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert e.inputs.load_inputs()[-1] == manifest["inputs"]
    for name, digest in manifest["sources"].items():
        assert e.norm.sha256(e.inputs.ROOT / name) == digest, name
    for name, digest in manifest["outputs"].items():
        assert e.norm.sha256(OUT / name) == digest, name
    rows = list(e.norm.read_jsonl(OUT / "cases.jsonl"))
    summary = aggregate(rows)
    assert summary == json.loads((OUT / "summary.json").read_text())
    write_report(summary, rows)
    print("VERIFIED_REPORT_REPLAY_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    replay() if parser.parse_args().report_only else main()
