"""Dev-only lexical overlap and weighted norm-RRF ablations on frozen top-5 articles.

All quote windows, dense vectors, input queries, article ranks and budgets are fixed.
Gold is consulted only after every candidate queue and context has been built.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics

import numpy as np

from scripts import eval_norm_candidate_pools_v7 as v7
from scripts import eval_norm_ranking_metrics as metrics
from index.dense import cache_paths
from index.error_analysis import paired_group_bootstrap

e = v7.e
OUT = e.inputs.ANALYSIS / "norm_lexical_overlap_v8"
REPORT = e.inputs.ROOT / "evals/reports/norm_lexical_overlap_v8.md"
KS = (5, 10, 20)
PROTOCOL = {
    "articles": 5, "fixed_quotes": "raw full-query BM25 b=.75 representative per norm",
    "base": "norm-level dense/BM25 RRF k=30, equal weights, top-40 quotes",
    "overlap": "distinct alphabetic tokens of len>=4; remove terms in >20% of law units; argument only",
    "smoothing": "matched weight/(total weight + 3*mean weight)",
    "overlap_weights": [0.25, 0.5], "bm25_weights": [1.5, 2., 3.],
    "pool_proposals": 10, "pool": 40, "max_chunks": 20, "budget": 3000,
    "final_score": "fusion_score / estimated_tokens^0.25",
    "split": "dev all-specific; no holdout or production changes",
}


def terms(text):
    return {t for t in e.tokenize(text) if len(t) >= 4 and t.isalpha()}


def build_lexicon(units):
    vocabulary = {nid: terms(u.text) for nid, u in units.items()}
    df = Counter(t for ts in vocabulary.values() for t in ts)
    common = {t for t, n in df.items() if n / len(vocabulary) > .20}
    vocabulary = {nid: ts - common for nid, ts in vocabulary.items()}
    idf = {t: 1 + math.log((len(vocabulary) + 1) / (df[t] + 1)) for t in df}
    return vocabulary, idf, common


def overlap_scores(argument, norm_ids, vocabulary, idf, weighted):
    query = terms(argument)
    result = {}
    for nid in norm_ids:
        ts = vocabulary[nid]
        weights = [idf[t] if weighted else 1. for t in ts]
        matched = sum(idf[t] if weighted else 1. for t in ts & query)
        mean = statistics.mean(weights) if weights else 1.
        result[nid] = matched / (sum(weights) + 3 * mean)
    return result


def norm_fusion(chunks, indices, dense, lexical, reps, bm25_weight=1.):
    """Rank each exact norm by its best window in each channel, then map to fixed quotes."""
    channels = []
    for values in (dense, lexical):
        maxima = {}
        for i in indices:
            for nid in chunks[i].norm_ids:
                if nid in reps:
                    maxima[nid] = max(maxima.get(nid, -math.inf), float(values[i]))
        assert set(maxima) == set(reps)
        channels.append(v7.ranked(maxima))
    # A physical quote can represent multiple norms: combine channels per norm,
    # then take the best represented norm, as in the frozen v7 baseline.
    norm_scores = defaultdict(float)
    for weight, order in zip((1., bm25_weight), channels, strict=True):
        for rank, nid in enumerate(order, 1):
            norm_scores[nid] += weight / (30 + rank)
    quote_scores = {}
    for nid, score in norm_scores.items():
        i = reps[nid]
        quote_scores[i] = max(quote_scores.get(i, -math.inf), score)
    return quote_scores


def add_overlap(base_scores, quote_overlap, weight):
    result = dict(base_scores)
    positive = sorted((i for i in result if quote_overlap[i] > 0),
                      key=lambda i: (-quote_overlap[i], i))
    for rank, i in enumerate(positive, 1):
        result[i] += weight / (30 + rank)
    return result


def order_and_pack(pool, scores, costs):
    order = sorted(pool, key=lambda i: (-scores[i] / costs[i] ** .25, i))
    return order, v7.v6.b5.greedy(order, costs)


def main():
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    prior = json.loads((v7.OUT / "meta.json").read_text())
    v5_meta = json.loads((v7.v6.b5.OUT / "meta.json").read_text())
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    assert prior["inputs"] == hashes
    prior_packs = {(r["case_id"], r["method"]): r
                   for r in e.norm.read_jsonl(v7.OUT / "packs.jsonl")}
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    vocab, idf, common = build_lexicon(units)
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, c in enumerate(chunks):
        for a in {e.article_key(n) for n in c.norm_ids}:
            by_article[a].append(i)
    queries = {q["case_id"]: q for q in queries}
    primary = {cid for cid, c in cases.items()
               if e.norm.gold_cohort(e.norm.resolved_gold_units(c, units)) == "all_specific"}
    assert len(primary) == 129
    rows = []
    used_files = set()
    for number, cid in enumerate(sorted(primary), 1):
        saved_path = e.DIR / f"case_{cid}.json"
        assert e.norm.sha256(saved_path) == v4_meta["case_sha256"][saved_path.name]
        used_files.add(saved_path)
        saved = json.loads(saved_path.read_text())
        views = saved["query_views"]
        vectors = []
        for query in views["full"]:
            path = e.DIR / "embeddings" / (e.digest([
                v4_meta["manifest"]["inputs"]["model"], 8192, e.DENSE_QUERY_PREFIX, query]) + ".npy")
            assert e.norm.sha256(path) == v5_meta["query_vectors_sha256"][path.name]
            used_files.add(path)
            vectors.append(np.load(path, allow_pickle=False))
        dense = (raw @ e.normalize(np.stack(vectors)).T).max(axis=1)
        lexical = bm25.get_scores(e.tokenize(queries[cid]["blind_query"]))
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        reps = v7.representatives(chunks, indices, lexical, articles)
        base_scores = norm_fusion(chunks, indices, dense, lexical, reps)
        expected, _ = v7.norm_scores(chunks, indices, dense, lexical, reps)
        assert base_scores == expected
        base_order = v7.ranked(base_scores)
        base_pool = base_order[:40]
        variants = {"base": (base_pool, base_scores)}
        for weight in PROTOCOL["bm25_weights"]:
            scores = norm_fusion(chunks, indices, dense, lexical, reps, weight)
            variants[f"bm25_{weight:g}"] = (v7.ranked(scores)[:40], scores)
        for name, weighted in (("plain", False), ("idf", True)):
            norm_overlap = overlap_scores(views["argument"], reps, vocab, idf, weighted)
            quote_overlap = {i: 0. for i in base_scores}
            for nid, i in reps.items():
                quote_overlap[i] = max(quote_overlap[i], norm_overlap[nid])
            proposals = [i for i in sorted(quote_overlap, key=lambda i: (-quote_overlap[i], i))
                         if quote_overlap[i] > 0 and i not in base_pool][:10]
            extended = base_pool + proposals
            depth = base_order[:len(extended)]
            variants[f"{name}_proposals"] = (extended, base_scores)
            variants[f"{name}_depth"] = (depth, base_scores)
            for weight in PROTOCOL["overlap_weights"]:
                scores = add_overlap(base_scores, quote_overlap, weight)
                variants[f"{name}_rerank_{weight:g}"] = (base_pool, scores)
                variants[f"{name}_joint_{weight:g}"] = (extended, scores)
                variants[f"{name}_depth_rerank_{weight:g}"] = (depth, scores)
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for method, (pool, scores) in variants.items():
            order, selected = order_and_pack(pool, scores, costs)
            assert len(pool) == len(set(pool)) and len(selected) <= 20
            assert sum(costs[i] for i in selected) <= 3000
            if method == "base":
                reference = prior_packs[cid, "norm_base"]
                assert [chunks[i].chunk_id for i in pool] == reference["pool"]
                assert [chunks[i].chunk_id for i in selected] == reference["selected"]
            norm_order = metrics.unique_norms(order, chunks)
            rows.append({"case_id": cid, "method": method,
                         "pool": [chunks[i].chunk_id for i in pool],
                         "norm_order": norm_order,
                         "selected": [chunks[i].chunk_id for i in selected],
                         "ranking": metrics.ranking_metrics(norm_order, golds, units),
                         "context": metrics.context_metrics(selected, chunks, golds, units),
                         "pool_hier_found": sum(any(e.norm.is_match(g, chunks[i], units) for i in pool)
                                                for g in golds)})
        if number % 30 == 0:
            print(f"evaluated {number}/129", flush=True)
    summary = metrics.summarize(rows)
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    for method, rr in by_method.items():
        summary[method]["pool_hier_found"] = sum(r["pool_hier_found"] for r in rr)
        summary[method]["mean_pool"] = statistics.mean(len(r["pool"]) for r in rr)
    baseline = summary["base"]
    assert baseline["context"]["hierarchy_found"] == 94
    old = json.loads((metrics.OUT / "summary.json").read_text())["v7/norm_base"]
    assert all(baseline[k] == old[k] for k in ("ranking", "context"))
    OUT.mkdir(exist_ok=True)
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    sources = [e.inputs.ROOT / x for x in (
        "scripts/eval_norm_lexical_overlap_v8.py", "scripts/eval_norm_candidate_pools_v7.py",
        "scripts/eval_norm_ranking_metrics.py", "scripts/eval_exact_norm_current_v3.py",
        "scripts/eval_norm_search_ablation_v4.py", "scripts/eval_exact_norm_funnel.py")]
    sources += [v7.OUT / "meta.json", v7.OUT / "packs.jsonl", v7.v6.b5.OUT / "meta.json",
                e.DIR / "results.meta.json", metrics.OUT / "summary.json", raw_path]
    sources += sorted(used_files)
    manifest = {"protocol": PROTOCOL, "inputs": hashes, "cases": 129, "gold": 164,
                "common_terms": len(common), "methods": len(summary),
                "sources": {str(p.relative_to(e.inputs.ROOT)): e.norm.sha256(p) for p in sources},
                "outputs": {name: e.norm.sha256(OUT / name) for name in ("cases.jsonl", "summary.json")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    report(summary, manifest, rows)
    print(f"COMPLETE {len(summary)} methods")


def report(summary, manifest, rows):
    chosen_baseline = json.loads((metrics.OUT / "summary.json").read_text())["v5/length_0.25_pool40"]
    assert chosen_baseline["context"]["hierarchy_found"] == 95
    lines = ["# Совпадение слов довода и веса BM25 при поиске норм · dev", "",
             "129 кейсов с точными gold-нормами, 164 вхождения. Top-5 статей, полный запрос для BM25/dense, "
             "аргумент без claim для нового лексического сигнала. m700, dense 8192, цитаты по BM25 b=.75, "
             "RRF k=30 и лимит 20/3000 фиксированы. Holdout не использован.", "",
             "## Методы", "",
             "- `base`: RRF по нормам, равные веса BM25/dense, top-40; итоговая очередь score / cost^0.25.",
             "- `bm25_*`: меняется только вес BM25 в нормальном RRF; цитаты и бюджет фиксированы.",
             "- `plain` и `idf`: доля разных слов нормы, встреченных в аргументе. Слова длиной менее 4, числа "
             "и слова более чем в 20% единиц закона исключены. Знаменатель сглажен тремя средними весами слов. "
             "Для `idf` веса слов вычислены по частоте единиц закона без gold.",
             "- `rerank`: тот же пул top-40; overlap даёт дополнительный RRF-голос только при ненулевом совпадении. "
             "`proposals`: добавить до 10 новых цитат по overlap без изменения оценки; `joint`: добавить и ранжировать. "
             "`depth`: столько же дополнительных цитат из глубины исходного RRF.", "",
             "Строгие Hit/Recall/NDCG@K считаются по уникальным norm_id первой встречи в очереди до упаковки. "
             "Контекст оценивается отдельно по иерархическому ID, строгому ID и покрытию исходного текста. "
             "В таблице макро метрики по кейсам; количество найденных норм — из 164.", "",
             "Сохранённая ранее база с мягким штрафом имеет 95/164 и 65/129 полностью покрытых кейсов; "
             "её строгие Hit/Recall/NDCG@10: "
             f"{chosen_baseline['ranking']['10']['hit']:.4f}/"
             f"{chosen_baseline['ranking']['10']['recall']:.4f}/"
             f"{chosen_baseline['ranking']['10']['ndcg']:.4f}. "
             "Здесь изолированное исходное сравнение `base` — нормальный RRF v7 (94/164). "
             "Обе базы используют те же статьи, цитаты и бюджет.", "",
             "## Результаты", "",
             "| Метод | Пул hier | Hit@10 | Recall@10 | NDCG@10 | Recall@20 | Контекст hier | Контекст strict | Все нормы | Текст |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, s in summary.items():
        a = s["ranking"]["10"]
        c = s["context"]
        lines.append(f"| {method} | {s['pool_hier_found']}/164 | {a['hit']:.4f} | {a['recall']:.4f} | "
                     f"{a['ndcg']:.4f} | {s['ranking']['20']['recall']:.4f} | "
                     f"{c['hierarchy_found']}/164 | {c['strict_found']}/164 | "
                     f"{c['hierarchy_all']:.4f} | {c['coverage']:.4f} |")
    _, cases, articles, chunks, units, _ = e.inputs.load_inputs()
    by_case = {(r["case_id"], r["method"]): r for r in rows}
    cids = sorted({r["case_id"] for r in rows})
    groups = [cases[cid]["case_group_id"] for cid in cids]
    chosen = "idf_joint_0.5"
    def paired(section, key):
        def value(cid, method):
            data = by_case[cid, method][section]
            return data["10"][key] if section == "ranking" else data[key]
        return paired_group_bootstrap(
            [value(cid, "base") for cid in cids],
            [value(cid, chosen) for cid in cids], groups, samples=2000)
    lines += ["", "## Парное сравнение с исходным norm-RRF", "",
              "Разница `idf_joint_0.5 − base`; 95% интервалы получены повторной выборкой "
              "групп исходных кейсов (2000 повторов). Эти интервалы описывают один выбранный вариант "
              "после разведочного перебора на dev; они не являются независимой оценкой качества.", "",
              "| Показатель | Разница | Интервал |", "|---|---:|---:|"]
    for label, section, key in (("Recall@10", "ranking", "recall"),
                                ("NDCG@10", "ranking", "ndcg"),
                                ("Recall контекста hier", "context", "hierarchy_recall"),
                                ("Покрытие текста", "context", "coverage")):
        ci = paired(section, key)
        lines.append(f"| {label} | {ci.mean_delta:+.4f} | [{ci.low:+.4f}; {ci.high:+.4f}] |")
    cmap = {c.chunk_id: c for c in chunks}
    gained, lost, residual = [], [], []
    for cid in cids:
        old, new = by_case[cid, "base"], by_case[cid, chosen]
        old_pack = [cmap[i] for i in old["selected"]]
        new_pack = [cmap[i] for i in new["selected"]]
        new_pool = [cmap[i] for i in new["pool"]]
        for g in e.norm.resolved_gold_units(cases[cid], units):
            was = any(e.norm.is_match(g, c, units) for c in old_pack)
            now = any(e.norm.is_match(g, c, units) for c in new_pack)
            if now and not was:
                gained.append(g.norm_id)
            elif was and not now:
                lost.append(g.norm_id)
            if not now:
                reason = ("article" if e.article_key(g.norm_id) not in articles[cid][:5]
                          else "selection" if any(e.norm.is_match(g, c, units) for c in new_pool)
                          else "pool")
                residual.append((reason, g.norm_id, len(terms(units[g.norm_id].text))))
    assert len(gained) - len(lost) == 108 - 94
    counts = Counter(reason for reason, _, _ in residual)
    missed_norms = Counter(nid for _, nid, _ in residual)
    gained_norms = Counter(gained)
    lines += ["", "## Разбор изменений и оставшихся ошибок", "",
              f"С добавлением кандидатов без перестановки (`idf_proposals`) контекст получает 99/164 норм; "
              f"равноглубокий контроль (`idf_depth`) — 96/164. "
              f"Перестановка в прежнем пуле (`idf_rerank_0.5`) даёт 99/164. "
              f"Совместный вариант даёт 108/164: {len(gained)} новых попаданий и {len(lost)} потери "
              "по сравнению с исходным norm-RRF. Прирост не следует складывать из отдельных абляций: "
              "расширение пула и перестановка взаимодействуют.", "",
              "Из 16 новых попаданий " + ", ".join(
                  f"`{nid}` — {count}" for nid, count in gained_norms.most_common(3)) +
              ". Концентрация выигрыша на нескольких повторяющихся нормах требует проверки на независимом наборе "
              "после выбора метода.", "",
              f"После совместного варианта остаётся {len(residual)} потерь: "
              f"статья вне top-5 — {counts['article']}, норма вне пула — {counts['pool']}, "
              f"норма в пуле, но вне контекста — {counts['selection']}. "
              f"Медиана числа разных слов в текстах норм, потерянных при формировании пула: "
              f"{statistics.median(n for reason, _, n in residual if reason == 'pool'):g}. "
              "Это признак коротких формулировок, но отдельные отсылки вручную ещё не проверены.", "",
              "Частые оставшиеся нормы: " + ", ".join(
                  f"`{nid}` ({count})" for nid, count in missed_norms.most_common(5)) + ".", "",
              "Увеличение веса BM25 до 2 поднимает Recall@10 до 0.4096, но сокращает "
              "покрытие контекста до 87/164. Для выбора рабочего метода одного Recall@10 недостаточно.", ""]
    lines += ["", "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_lexical_overlap_v8",
              ".venv/bin/python -m scripts.eval_norm_lexical_overlap_v8 --report-only", "```", "",
              "В `data/analysis/norm_lexical_overlap_v8/` сохранены покейсовые рейтинги, пулы, контексты, "
              "метрики и SHA-256 входов, кода и результатов.", ""]
    REPORT.write_text("\n".join(lines))


def replay():
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert e.inputs.load_inputs()[-1] == manifest["inputs"]
    for name, digest in manifest["sources"].items():
        assert e.norm.sha256(e.inputs.ROOT / name) == digest, name
    for name, digest in manifest["outputs"].items():
        assert e.norm.sha256(OUT / name) == digest, name
    rows = list(e.norm.read_jsonl(OUT / "cases.jsonl"))
    summary = metrics.summarize(rows)
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    for method, rr in by_method.items():
        summary[method]["pool_hier_found"] = sum(r["pool_hier_found"] for r in rr)
        summary[method]["mean_pool"] = statistics.mean(len(r["pool"]) for r in rr)
    assert summary == json.loads((OUT / "summary.json").read_text())
    report(summary, manifest, rows)
    print("VERIFIED_REPORT_REPLAY_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    replay() if parser.parse_args().report_only else main()
