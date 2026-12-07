"""Dev-only top-10 article norm search with fixed scores, pools and budgets."""

import argparse
from collections import defaultdict
import json
import math
import statistics

import numpy as np

from scripts import eval_norm_lexical_overlap_v8 as v8
from scripts import eval_norm_structure_refs_top10_v9 as v9
from scripts import eval_norm_fragment_diversity_v10 as v10
from scripts import eval_norm_packing_v11 as v11
from scripts import eval_norm_ranking_metrics as metrics
from index.dense import cache_paths

e = v8.e
OUT = e.inputs.ANALYSIS / "norm_top10_articles_v13"
REPORT = e.inputs.ROOT / "evals/reports/norm_top10_articles_v13.md"
BASELINE = e.inputs.ROOT / "evals/baselines/exact_norm_dev_v8_idf_joint.json"
PROTOCOL = {
    "articles": [5, 10], "quote": "full-query BM25 b=.75 representative per norm",
    "scores": "norm-level dense/BM25 RRF k30 plus IDF overlap vote 0.5",
    "pool": "RRF top40 plus 10 IDF proposals",
    "dense_proposals": "v10 max fragment dense RRF vote, up to 10 new quotes",
    "tail_quota": [2, 4], "tail": "per article rank 6-10 from top10 scores; preserve top5 pool",
    "union": "top5 and top10 base pools, top10 scores",
    "protected_head": 5, "budgets": ["20/3000", "30/3000"],
    "split": "dev all-specific; no gold in selection, no holdout or production change",
}


def build_pool(chunks, indices, articles, dense, lexical, argument, vocabulary, idf):
    reps = v8.v7.representatives(chunks, indices, lexical, articles)
    scores = v8.norm_fusion(chunks, indices, dense, lexical, reps)
    base = v8.v7.ranked(scores)[:40]
    overlap = v8.overlap_scores(argument, reps, vocabulary, idf, True)
    quote_overlap = {i: 0. for i in scores}
    for nid, i in reps.items():
        quote_overlap[i] = max(quote_overlap[i], overlap[nid])
    pool = base + v10.proposals(base, quote_overlap)
    return pool, v8.add_overlap(scores, quote_overlap, .5), reps


def tail_proposals(pool5, scores10, chunks, articles10, n):
    """At most n quotes per newly admitted article, without gold labels."""
    have = set(pool5)
    result = []
    for article in articles10[5:10]:
        local = [i for i in scores10 if e.article_key(chunks[i].norm_ids[0]) == article
                 and i not in have]
        result += sorted(local, key=lambda i: (-scores10[i], i))[:n]
    return list(dict.fromkeys(pool5 + result))


def order_pack(pool, scores, costs, slots, head=()):
    order = sorted(pool, key=lambda i: (-scores[i] / costs[i] ** .25, i))
    if head:
        prefix = list(head)
        assert len(prefix) == len(set(prefix)) and set(prefix) <= set(pool)
        order = prefix + [i for i in order if i not in prefix]
    return order, v8.v7.v6.b5.greedy(order, costs, slots=slots)


def safe_append(base, extras, costs, slots=30, budget=3000):
    """Keep the complete top-5 pack; append fitting tail quotes only."""
    selected = list(base)
    remaining = budget - sum(costs[i] for i in selected)
    assert remaining >= 0 and len(selected) <= slots
    for i in extras:
        if i not in selected and len(selected) < slots and costs[i] <= remaining:
            selected.append(i)
            remaining -= costs[i]
    return selected


def aggregate(rows):
    result = metrics.summarize(rows)
    for method, s in result.items():
        rr = [r for r in rows if r["method"] == method]
        s["pool_hier_found"] = sum(r["pool_hier_found"] for r in rr)
        s["tail_pool_found"] = sum(r["tail_pool_found"] for r in rr)
        s["tail_context_found"] = sum(r["tail_context_found"] for r in rr)
        s["mean_pool"] = statistics.mean(r["pool_count"] for r in rr)
        s["mean_selected"] = statistics.mean(r["selected_count"] for r in rr)
        s["mean_tokens"] = statistics.mean(r["tokens"] for r in rr)
    return result


def main():
    frozen = json.loads(BASELINE.read_text())
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    assert hashes == frozen["input_sha256"]
    for predecessor in (v9, v10, v11):
        manifest = json.loads((predecessor.OUT / "manifest.json").read_text())
        assert manifest["inputs"] == hashes
        for name, digest in manifest["sources"].items():
            assert e.norm.sha256(e.inputs.ROOT / name) == digest, name
        for name, digest in manifest["outputs"].items():
            assert e.norm.sha256(predecessor.OUT / name) == digest, name
    old_v8 = {r["case_id"]: r for r in e.norm.read_jsonl(v8.OUT / "cases.jsonl")
              if r["method"] == "idf_joint_0.5"}
    old_v9 = {r["case_id"]: r for r in e.norm.read_jsonl(v9.OUT / "cases.jsonl")
              if r["method"] == "a10/frozen"}
    old_v10 = {r["case_id"]: r for r in e.norm.read_jsonl(v10.OUT / "cases.jsonl")
               if r["method"] == "dense_proposals"}
    old_v11 = {r["case_id"]: r for r in e.norm.read_jsonl(v11.OUT / "cases.jsonl")
               if r["method"] == "slots30"}
    assert all(len(x) == 129 for x in (old_v8, old_v9, old_v10, old_v11))
    v5_meta = json.loads((v8.v7.v6.b5.OUT / "meta.json").read_text())
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    vocabulary, idf, _ = v8.build_lexicon(units)
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, c in enumerate(chunks):
        for article in {e.article_key(n) for n in c.norm_ids}:
            by_article[article].append(i)
    queries = {q["case_id"]: q for q in queries}
    primary = {cid for cid, c in cases.items()
               if e.norm.gold_cohort(e.norm.resolved_gold_units(c, units)) == "all_specific"}
    assert len(primary) == 129
    rows, used_files = [], set()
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
        full_vectors = vectors_for(views["full"])
        fragment_vectors = vectors_for(views["fragments"])
        dense = (raw @ full_vectors.T).max(axis=1)
        fragment_dense = raw @ fragment_vectors.T
        lexical = bm25.get_scores(e.tokenize(queries[cid]["blind_query"]))
        article_order = article_rankings[cid]
        pools = {}
        for cutoff in PROTOCOL["articles"]:
            articles = article_order[:cutoff]
            indices = sorted({i for a in articles for i in by_article[a]})
            pool, scores, reps = build_pool(chunks, indices, articles, dense, lexical,
                                            views["argument"], vocabulary, idf)
            votes = v10.fragment_quote_votes(chunks, indices, reps, fragment_dense)
            added = v10.proposals(pool, votes)
            depth = pool + v10.proposals(pool, scores, len(added))
            pools[cutoff] = {"base": (pool, scores), "dense": (pool + added, scores),
                             "depth": (depth, scores)}
        pool5, scores5 = pools[5]["base"]
        pool10, scores10 = pools[10]["base"]
        assert [chunks[i].chunk_id for i in pool5] == old_v8[cid]["pool"]
        assert [chunks[i].chunk_id for i in pool10] == old_v9[cid]["pool"]
        assert [chunks[i].chunk_id for i in pools[5]["dense"][0]] == old_v10[cid]["pool"]
        union = list(dict.fromkeys(pool5 + pool10))
        pool_scores = dict(scores10)
        assert set(union) <= set(pool_scores)
        variants = {}
        for cutoff in (5, 10):
            for label, item in pools[cutoff].items():
                if cutoff == 5 and label == "depth":
                    continue
                variants[f"a{cutoff}_{label}"] = (*item, ())
        variants["a10_union"] = (union, pool_scores, ())
        head5, _ = order_pack(pool5, scores5, costs, 20)
        variants["a10_union_protect5"] = (union, pool_scores, tuple(head5[:5]))
        for n in PROTOCOL["tail_quota"]:
            tail = tail_proposals(pool5, scores10, chunks, article_order, n)
            combined_scores = {i: scores5[i] if i in scores5 else scores10[i] for i in tail}
            variants[f"a10_tail{n}"] = (tail, combined_scores, ())
            if n == 4:
                variants["a10_tail4_safe"] = (tail, combined_scores, ())
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for variant, (pool, scores, head) in variants.items():
            assert len(pool) == len(set(pool))
            for slots in (20, 30):
                if variant == "a10_tail4_safe" and slots != 30:
                    continue
                method = f"{variant}_slots{slots}"
                if variant == "a10_tail4_safe":
                    base_order, base_selected = order_pack(pool5, scores5, costs, slots)
                    tail_order = sorted((i for i in pool if i not in pool5),
                                        key=lambda i: (-scores10[i] / costs[i] ** .25, i))
                    order = base_order + tail_order
                    selected = safe_append(base_selected, tail_order, costs, slots)
                else:
                    order, selected = order_pack(pool, scores, costs, slots, head)
                assert len(selected) <= slots and sum(costs[i] for i in selected) <= 3000
                ids = [chunks[i].chunk_id for i in selected]
                if method == "a5_base_slots20":
                    assert ids == old_v8[cid]["selected"]
                if method == "a5_base_slots30":
                    assert ids == old_v11[cid]["selected"]
                if method == "a5_dense_slots20":
                    assert ids == old_v10[cid]["selected"]
                if method == "a10_base_slots20":
                    assert ids == old_v9[cid]["selected"]
                tail_golds = [g for g in golds if e.article_key(g.norm_id) in article_order[5:10]]
                rows.append({"case_id": cid, "method": method,
                             "pool": [chunks[i].chunk_id for i in pool],
                             "selected": ids, "pool_count": len(pool),
                             "selected_count": len(selected), "tokens": sum(costs[i] for i in selected),
                             "ranking": metrics.ranking_metrics(metrics.unique_norms(order, chunks), golds, units),
                             "context": metrics.context_metrics(selected, chunks, golds, units),
                             "pool_hier_found": sum(any(e.norm.is_match(g, chunks[i], units)
                                                       for i in pool) for g in golds),
                             "tail_pool_found": sum(any(e.norm.is_match(g, chunks[i], units)
                                                       for i in pool) for g in tail_golds),
                             "tail_context_found": sum(any(e.norm.is_match(g, chunks[i], units)
                                                          for i in selected) for g in tail_golds)})
        if number % 30 == 0:
            print(f"evaluated {number}/129", flush=True)
    summary = aggregate(rows)
    frozen_summary = json.loads((v8.OUT / "summary.json").read_text())["idf_joint_0.5"]
    assert summary["a5_base_slots20"]["context"] == frozen_summary["context"]
    OUT.mkdir(exist_ok=True)
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    sources = [e.inputs.ROOT / name for name in (
        "scripts/eval_norm_top10_articles_v13.py", "scripts/eval_norm_lexical_overlap_v8.py",
        "scripts/eval_norm_structure_refs_top10_v9.py", "scripts/eval_norm_fragment_diversity_v10.py",
        "scripts/eval_norm_packing_v11.py", "scripts/eval_norm_ranking_metrics.py",
        "evals/baselines/exact_norm_dev_v8_idf_joint.json")]
    for predecessor in (v8, v9, v10, v11):
        sources += [predecessor.OUT / n for n in ("manifest.json", "cases.jsonl", "summary.json")]
    sources += [v8.v7.v6.b5.OUT / "meta.json", e.DIR / "results.meta.json", raw_path]
    sources += sorted(used_files)
    manifest = {"protocol": PROTOCOL, "inputs": hashes, "cases": 129, "gold": 164,
                "methods": len(summary),
                "sources": {str(p.relative_to(e.inputs.ROOT)): e.norm.sha256(p) for p in sources},
                "outputs": {name: e.norm.sha256(OUT / name) for name in ("cases.jsonl", "summary.json")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_report(summary, rows, cases, chunks, units, article_rankings)
    print(f"COMPLETE {len(summary)} methods")


def write_report(summary, rows, cases, chunks, units, article_rankings):
    cmap = {c.chunk_id: c for c in chunks}
    by_case = {(r["case_id"], r["method"]): r for r in rows}
    selected_methods = ("a5_base_slots20", "a5_base_slots30", "a5_dense_slots20",
                        "a5_dense_slots30", "a10_base_slots20", "a10_base_slots30",
                        "a10_dense_slots20", "a10_dense_slots30", "a10_depth_slots30",
                        "a10_union_slots30", "a10_union_protect5_slots30",
                        "a10_tail2_slots30", "a10_tail4_slots30", "a10_tail4_safe_slots30")
    lines = ["# Поиск норм в top-10 статьях · dev", "",
             "129 кейсов /164 точные gold-нормы. Зафиксированы корпус m700, запросы, "
             "dense 8192 и рейтинг статей; меняется только префикс top-5/top-10 и способ "
             "формирования пула норм. Gold используется после отбора. Holdout и рабочий pipeline "
             "не затронуты.", "",
             "## Варианты", "",
             "- `base`: тот же v8 norm-RRF + IDF overlap, top-40 плюс до 10 кандидатов.",
             "- `dense`: до 10 дополнительных кандидатов по сохранённым dense-векторам фрагментов "
             "довода; `depth`: столько же кандидатов из глубины исходного рейтинга.",
             "- `union`: объединение пулов top-5 и top-10 с оценками top-10; `protect5` "
             "сохраняет первые пять цитат top-5 в начале очереди.",
             "- `tail2/4`: сохранить пул top-5 и добавить 2 или 4 лучших кандидата из каждой "
             "статьи с мест 6–10. Ни один вариант не использует gold для ранжирования.",
             "- `tail4_safe`: сначала целиком сохранить контекст top-5 при 30 местах, затем "
             "добавить только помещающиеся в оставшиеся токены цитаты статей 6–10.",
             "- `slots20/30`: одинаковый лимит 3000 оценочных токенов, разные пределы "
             "числа отдельных чанков. Стоимость — ceil(chars/3) без оформления.", "",
             "## Основные результаты", "",
             "| Метод | Пул hier | Контекст hier | Контекст strict | Все кейсы | Текст | Tail в пуле | Tail в контексте | Средн. чанков | +нормы | −нормы |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in selected_methods:
        s = summary[method]
        gain = loss = 0
        for cid in sorted({r["case_id"] for r in rows}):
            old = [cmap[x] for x in by_case[cid, "a5_base_slots20"]["selected"]]
            new = [cmap[x] for x in by_case[cid, method]["selected"]]
            for gold in e.norm.resolved_gold_units(cases[cid], units):
                was = any(e.norm.is_match(gold, c, units) for c in old)
                now = any(e.norm.is_match(gold, c, units) for c in new)
                gain += now and not was
                loss += was and not now
        c = s["context"]
        lines.append(f"| {method} | {s['pool_hier_found']}/164 | {c['hierarchy_found']}/164 | "
                     f"{c['strict_found']}/164 | {c['hierarchy_all']:.4f} | {c['coverage']:.4f} | "
                     f"{s['tail_pool_found']}/8 | {s['tail_context_found']}/8 | "
                     f"{s['mean_selected']:.2f} | {gain} | {loss} |")
    lines += ["", "## Контроль рейтинга", "",
              "Строгие Hit@10/Recall@10/NDCG@10 до бюджетной упаковки:", "",
              "| Метод | Hit@10 | Recall@10 | NDCG@10 |",
              "|---|---:|---:|---:|"]
    for method in selected_methods:
        a = summary[method]["ranking"]["10"]
        lines.append(f"| {method} | {a['hit']:.4f} | {a['recall']:.4f} | {a['ndcg']:.4f} |")
    tail_total = sum(e.article_key(g.norm_id) in article_rankings[cid][5:10]
                     for cid in sorted({r["case_id"] for r in rows})
                     for g in e.norm.resolved_gold_units(cases[cid], units))
    outside10 = sum(e.article_key(g.norm_id) not in article_rankings[cid][:10]
                    for cid in sorted({r["case_id"] for r in rows})
                    for g in e.norm.resolved_gold_units(cases[cid], units))
    assert tail_total == 8 and outside10 == 12
    lines += ["", "## Вывод", "",
              f"Среди 164 gold-норм только {tail_total} находятся в статьях на местах 6–10; "
              f"ещё {outside10} относятся к статьям за пределами top-10. При прямом расширении "
              "v8 до top-10 доступность в пуле падает с 119 до 112 норм, а итоговый "
              "контекст — со 108 до 95 при 20 местах и до 96 при 30 местах. "
              "Новые статьи меняют глобальный RRF-порядок и вытесняют старые попадания.", "",
              "Два или четыре кандидата из каждой новой статьи сохраняют исходный пул "
              "top-5 и дают до 7/8 tail-норм в пуле, но при 30 местах только одна "
              "доходит до контекста. Вариант `tail4_safe` сохраняет весь контекст "
              "top-5 и добавляет лишь помещающиеся цитаты: новых gold-норм он не нашёл. "
              "Потолок сейчас задают рейтинг внутри общего бюджета и стоимость цитат, "
              "а простое расширение списка статей не помогает.", "",
              "Top-10 можно исследовать как отдельный fallback с проверяемым условием "
              "включения, но эти данные не поддерживают замену основного top-5 поиска. "
              "Это диагностическое сравнение dev; генератор и holdout не оценивались.", ""]
    lines += ["", "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_top10_articles_v13",
              ".venv/bin/python -m scripts.eval_norm_top10_articles_v13 --report-only", "```", "",
              "Покейсовые пулы/контексты и SHA-256 исходных данных: "
              "`data/analysis/norm_top10_articles_v13/`.", ""]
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
    _, cases, article_rankings, chunks, units, _ = e.inputs.load_inputs()
    write_report(summary, rows, cases, chunks, units, article_rankings)
    print("VERIFIED_REPORT_REPLAY_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    replay() if parser.parse_args().report_only else main()
