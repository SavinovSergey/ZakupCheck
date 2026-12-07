"""Frozen dev v9: structural lexical context, explicit citations, article top-10.

No gold is used to form pools, score candidates, or pack context. The v8
IDF-joint baseline is reproduced exactly before comparing the ablations.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
import re
import statistics

import numpy as np

from scripts import eval_norm_lexical_overlap_v8 as v8
from scripts import eval_norm_ranking_metrics as metrics
from index.dense import cache_paths

e = v8.e
OUT = e.inputs.ANALYSIS / "norm_structure_refs_top10_v9"
REPORT = e.inputs.ROOT / "evals/reports/norm_structure_refs_top10_v9.md"
BASELINE = e.inputs.ROOT / "evals/baselines/exact_norm_dev_v8_idf_joint.json"
REFERENCE = re.compile(r"\bстать(?:ей|ею|и|ю)\s+(\d+(?:\.\d+)?)\b", re.I)
PROTOCOL = {
    "baseline": "v8 idf_joint_0.5 frozen top-5",
    "structure": "own norm text + article heading + first parent paragraph; IDF overlap vote 0.5",
    "reference": "explicit source-unit citation of an article in frozen article top-5 or top-10; vote 0.5",
    "pool": "base norm RRF top-40 plus up to 10 proposals; reference adds up to 10 more",
    "depth_control": "same additional number of candidates from baseline order",
    "articles": [5, 10], "max_chunks": 20, "budget": 3000,
    "split": "dev all-specific; no holdout or production change",
}


def structural_terms(unit, units, common):
    own = v8.terms(unit.text)
    article = units[f"44FZ:{unit.edition_id}:art.{unit.article}"]
    extra = v8.terms(article.title or article.text.splitlines()[0])
    parent = units.get(unit.parent_norm_id)
    if parent is not None and parent.level == "part":
        extra |= v8.terms(parent.text.splitlines()[0])
    return (own | extra) - common


def cited_articles(unit):
    """Only direct references written in this norm, never inherited parent text."""
    return {f"art.{m.group(1)}" for m in REFERENCE.finditer(unit.text)}


def quote_signal(norm_signal, reps, quote_set):
    result = {i: 0. for i in quote_set}
    for nid, i in reps.items():
        result[i] = max(result[i], norm_signal[nid])
    return result


def propose(base_pool, signal, n=10):
    have = set(base_pool)
    return [i for i in sorted(signal, key=lambda i: (-signal[i], i))
            if signal[i] > 0 and i not in have][:n]


def reference_signal(reps, units, article_order, cutoff):
    rank = {a: r for r, a in enumerate(article_order[:cutoff], 1)}
    result = {}
    for nid in reps:
        source = e.article_key(nid)
        targets = [rank[a] for a in cited_articles(units[nid]) if a in rank and a != source]
        result[nid] = (cutoff + 1 - min(targets)) / cutoff if targets else 0.
    return result


def prepare(chunks, units, raw, bm25, queries, article_rankings, cases, vocab, idf, common,
            v5_meta, v4_meta, prior_packs):
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for article in {e.article_key(nid) for nid in chunk.norm_ids}:
            by_article[article].append(i)
    structured = {nid: structural_terms(unit, units, common) for nid, unit in units.items()}
    primary = {cid for cid, c in cases.items()
               if e.norm.gold_cohort(e.norm.resolved_gold_units(c, units)) == "all_specific"}
    assert len(primary) == 129
    rows, used_files = [], set()
    for number, cid in enumerate(sorted(primary), 1):
        saved_path = e.DIR / f"case_{cid}.json"
        assert e.norm.sha256(saved_path) == v4_meta["case_sha256"][saved_path.name]
        used_files.add(saved_path)
        views = json.loads(saved_path.read_text())["query_views"]
        vectors = []
        for query in views["full"]:
            path = e.DIR / "embeddings" / (e.digest([
                v4_meta["manifest"]["inputs"]["model"], 8192, e.DENSE_QUERY_PREFIX, query]) + ".npy")
            assert e.norm.sha256(path) == v5_meta["query_vectors_sha256"][path.name]
            used_files.add(path)
            vectors.append(np.load(path, allow_pickle=False))
        dense = (raw @ e.normalize(np.stack(vectors)).T).max(axis=1)
        lexical = bm25.get_scores(e.tokenize(queries[cid]["blind_query"]))
        variants = {}
        for cutoff in PROTOCOL["articles"]:
            articles = article_rankings[cid][:cutoff]
            indices = sorted({i for a in articles for i in by_article[a]})
            reps = v8.v7.representatives(chunks, indices, lexical, articles)
            base_scores = v8.norm_fusion(chunks, indices, dense, lexical, reps)
            base_order = v8.v7.ranked(base_scores)
            base_pool = base_order[:40]
            raw_overlap = v8.overlap_scores(views["argument"], reps, vocab, idf, True)
            raw_quote = quote_signal(raw_overlap, reps, base_scores)
            raw_add = propose(base_pool, raw_quote)
            v8_pool = base_pool + raw_add
            v8_scores = v8.add_overlap(base_scores, raw_quote, .5)
            prefix = "a5" if cutoff == 5 else "a10"
            variants[prefix + "/frozen"] = (v8_pool, v8_scores)
            if cutoff == 5:
                structured_overlap = v8.overlap_scores(views["argument"], reps, structured, idf, True)
                structured_quote = quote_signal(structured_overlap, reps, base_scores)
                structured_scores = v8.add_overlap(base_scores, structured_quote, .5)
                structured_pool = base_pool + propose(base_pool, structured_quote)
                variants["a5/structure_rerank"] = (v8_pool, structured_scores)
                variants["a5/structure_joint"] = (structured_pool, structured_scores)
                # Keep the original norm-text signal and add only inherited
                # words as an independent, weaker channel.
                inherited = {nid: structured[nid] - vocab[nid] for nid in reps}
                inherited_overlap = v8.overlap_scores(views["argument"], reps, inherited, idf, True)
                inherited_quote = quote_signal(inherited_overlap, reps, base_scores)
                inherited_scores = v8.add_overlap(v8_scores, inherited_quote, .25)
                inherited_add = propose(v8_pool, inherited_quote)
                variants["a5/structure_bonus_rerank"] = (v8_pool, inherited_scores)
                variants["a5/structure_bonus_joint"] = (v8_pool + inherited_add, inherited_scores)
                inherited_depth = v8_pool + [i for i in v8.v7.ranked(v8_scores) if i not in v8_pool][
                    :len(inherited_add)]
                variants["a5/structure_bonus_depth"] = (inherited_depth, inherited_scores)
                # Reference path starts from the fixed v8 winner and only boosts
                # norms whose own text explicitly cites a ranked article.
                for target_cutoff in (5, 10):
                    link = reference_signal(reps, units, article_rankings[cid], target_cutoff)
                    link_quote = quote_signal(link, reps, base_scores)
                    add = propose(v8_pool, link_quote)
                    link_scores = v8.add_overlap(v8_scores, link_quote, .5)
                    label = f"a5/ref_target{target_cutoff}"
                    variants[label + "_joint"] = (v8_pool + add, link_scores)
                    deeper = [i for i in v8.v7.ranked(v8_scores) if i not in v8_pool][:len(add)]
                    variants[label + "_depth"] = (v8_pool + deeper, link_scores)
                # Control for structure: same pool size from deeper frozen score.
                depth = base_pool + [i for i in base_order if i not in base_pool][
                    :len(structured_pool) - len(base_pool)]
                variants["a5/structure_depth"] = (depth, structured_scores)
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for method, (pool, scores) in variants.items():
            order, selected = v8.order_and_pack(pool, scores, costs)
            assert len(pool) == len(set(pool)) and len(selected) <= 20
            assert sum(costs[i] for i in selected) <= 3000
            if method == "a5/frozen":
                old = prior_packs[cid]
                assert [chunks[i].chunk_id for i in pool] == old["pool"]
                assert [chunks[i].chunk_id for i in selected] == old["selected"]
            norm_order = metrics.unique_norms(order, chunks)
            rows.append({"case_id": cid, "method": method,
                         "pool": [chunks[i].chunk_id for i in pool],
                         "selected": [chunks[i].chunk_id for i in selected],
                         "ranking": metrics.ranking_metrics(norm_order, golds, units),
                         "context": metrics.context_metrics(selected, chunks, golds, units),
                         "pool_hier_found": sum(any(e.norm.is_match(g, chunks[i], units) for i in pool)
                                                for g in golds)})
        if number % 30 == 0:
            print(f"evaluated {number}/129", flush=True)
    return rows, used_files


def aggregate(rows):
    summary = metrics.summarize(rows)
    for method in summary:
        subset = [r for r in rows if r["method"] == method]
        summary[method]["pool_hier_found"] = sum(r["pool_hier_found"] for r in subset)
        summary[method]["mean_pool"] = statistics.mean(len(r["pool"]) for r in subset)
    return summary


def write_report(summary, rows):
    lines = ["# Структурный контекст, явные отсылки и top-10 статей · dev", "",
             "129 кейсов /164 точные gold-нормы. Зафиксированная база v8 `idf_joint_0.5` "
             "воспроизведена до идентичного пула и контекста в каждом кейсе. "
             "Корпус m700, запросы, dense 8192, выбор BM25-цитат и бюджет 20/3000 фиксированы. "
             "Gold не участвует в выборе. Holdout не использован.", "",
             "## Проверенные гипотезы", "",
             "1. `structure`: слова собственной нормы дополнены заголовком статьи и первой строкой родительской части. "
             "Оценивается IDF-пересечение с доводом; в контекст кладётся исходная цитата.",
             "2. `ref_target5/10`: только явная отсылка из собственного текста нормы к статье, "
             "которая уже есть в соответствующем префиксе фиксированного рейтинга статей. "
             "Отсылка даёт голос и до 10 новых кандидатов поверх v8.",
             "3. `a10/frozen`: та же формула v8 для десяти статей. Дополнительные статьи "
             "меняют конкурентный пул и ранги, что проверяется в метриках контекста.",
             "",
             "`structure_bonus` сохраняет исходный IDF-сигнал нормы и даёт отдельный голос "
             "только новым словам заголовка и родителя (вес 0.25). "
             "Для structure и reference есть контроль с равным расширением пула вглубь исходного рейтинга.", "",
             "## Результаты", "",
             "| Метод | Пул hier | Hit@10 | Recall@10 | NDCG@10 | Контекст hier | Контекст strict | Все нормы | Текст |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, s in summary.items():
        a = s["ranking"]["10"]
        c = s["context"]
        lines.append(f"| {method} | {s['pool_hier_found']}/164 | {a['hit']:.4f} | {a['recall']:.4f} | "
                     f"{a['ndcg']:.4f} | {c['hierarchy_found']}/164 | {c['strict_found']}/164 | "
                     f"{c['hierarchy_all']:.4f} | {c['coverage']:.4f} |")
    _, cases, article_rankings, chunks, units, _ = e.inputs.load_inputs()
    cmap = {c.chunk_id: c for c in chunks}
    paired = {(r["case_id"], r["method"]): r for r in rows}
    cids = sorted({r["case_id"] for r in rows})
    unavailable5 = available10 = pooled10 = selected10 = 0
    for cid in cids:
        ten_pool = [cmap[i] for i in paired[cid, "a10/frozen"]["pool"]]
        ten_selected = [cmap[i] for i in paired[cid, "a10/frozen"]["selected"]]
        for gold in e.norm.resolved_gold_units(cases[cid], units):
            article = e.article_key(gold.norm_id)
            if article in article_rankings[cid][:5]:
                continue
            unavailable5 += 1
            if article in article_rankings[cid][:10]:
                available10 += 1
                pooled10 += any(e.norm.is_match(gold, c, units) for c in ten_pool)
                selected10 += any(e.norm.is_match(gold, c, units) for c in ten_selected)
    assert unavailable5 == 20
    lines += ["", "## Где меняется результат", "",
              "В таблице ниже — новые и потерянные gold-нормы относительно top-5 v8. "
              "Одна и та же норма в разных кейсах учитывается отдельно.", "",
              "| Метод | Новых | Потеряно | Из 20 потерь статей top-5 возвращено |",
              "|---|---:|---:|---:|"]
    for method in summary:
        if method == "a5/frozen":
            continue
        gain = loss = recovered_articles = 0
        for cid in cids:
            a = [cmap[i] for i in paired[cid, "a5/frozen"]["selected"]]
            b = [cmap[i] for i in paired[cid, method]["selected"]]
            for gold in e.norm.resolved_gold_units(cases[cid], units):
                was = any(e.norm.is_match(gold, c, units) for c in a)
                now = any(e.norm.is_match(gold, c, units) for c in b)
                if now and not was:
                    gain += 1
                    recovered_articles += e.article_key(gold.norm_id) not in article_rankings[cid][:5]
                if was and not now:
                    loss += 1
        lines.append(f"| {method} | {gain} | {loss} | {recovered_articles} |")
    lines += ["", "## Интерпретация", "",
              f"Из {unavailable5} gold-норм за пределами top-5 только {available10} доступны в статьях 6–10. "
              f"При прямом запуске v8 на top-10 лишь {pooled10} попадают в пул и {selected10} — в контекст; "
              "15 прежних попаданий теряются из-за новой конкуренции внутри прежнего лимита.", "",
              "Добавление слов заголовка и родителя повышает ранние метрики в некоторых вариантах, "
              "но не улучшает количество норм в контексте: расширенный пул и перестановка вытесняют "
              "другие нужные цитаты. Вариант с отдельным слабым голосом родителя даёт "
              "Recall@10 0.4780, при 107/164 нормах в контексте против 108/164 у базы.", "",
              "Явные отсылки к статьям из top-5 дают 109/164 и более высокие Hit/Recall/NDCG@10, "
              "но 5 из 6 новых попаданий приходятся на п. 1 ч. 2 ст. 42; одновременно потеряно 5 норм. "
              "Это узкий выигрыш, не основание заменить зафиксированный метод без отдельной проверки.", ""]
    lines += ["", "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_structure_refs_top10_v9",
              ".venv/bin/python -m scripts.eval_norm_structure_refs_top10_v9 --report-only", "```", "",
              "В `data/analysis/norm_structure_refs_top10_v9/`: покейсовые пулы и контексты, "
              "summary.json и manifest.json с SHA-256 исходных данных, кешей, кода и результатов.", ""]
    REPORT.write_text("\n".join(lines))


def main():
    baseline = json.loads(BASELINE.read_text())
    queries, cases, articles, chunks, units, hashes = e.inputs.load_inputs()
    old_manifest = json.loads((v8.OUT / "manifest.json").read_text())
    old_summary = json.loads((v8.OUT / "summary.json").read_text())["idf_joint_0.5"]
    assert hashes == baseline["input_sha256"] == old_manifest["inputs"]
    assert e.norm.sha256(v8.OUT / "manifest.json") == baseline["source_manifest_sha256"]
    assert e.norm.sha256(v8.OUT / "cases.jsonl") == baseline["source_cases_sha256"]
    assert e.norm.sha256(v8.OUT / "summary.json") == baseline["source_summary_sha256"]
    assert e.norm.sha256(e.inputs.ROOT / "scripts/eval_norm_lexical_overlap_v8.py") == baseline["source_script_sha256"]
    prior_packs = {r["case_id"]: r for r in e.norm.read_jsonl(v8.OUT / "cases.jsonl")
                   if r["method"] == "idf_joint_0.5"}
    assert len(prior_packs) == 129
    v5_meta = json.loads((v8.v7.v6.b5.OUT / "meta.json").read_text())
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    vocab, idf, common = v8.build_lexicon(units)
    query_map = {q["case_id"]: q for q in queries}
    rows, used = prepare(chunks, units, raw, bm25, query_map, articles, cases,
                         vocab, idf, common, v5_meta, v4_meta, prior_packs)
    summary = aggregate(rows)
    assert summary["a5/frozen"] == old_summary
    OUT.mkdir(exist_ok=True)
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    sources = [e.inputs.ROOT / name for name in (
        "scripts/eval_norm_structure_refs_top10_v9.py", "scripts/eval_norm_lexical_overlap_v8.py",
        "scripts/eval_norm_ranking_metrics.py", "scripts/eval_norm_candidate_pools_v7.py",
        "scripts/eval_exact_norm_current_v3.py", "scripts/eval_norm_search_ablation_v4.py",
        "evals/baselines/exact_norm_dev_v8_idf_joint.json")]
    sources += [v8.OUT / "manifest.json", v8.OUT / "cases.jsonl", v8.OUT / "summary.json",
                v8.v7.v6.b5.OUT / "meta.json", e.DIR / "results.meta.json", raw_path]
    sources += sorted(used)
    manifest = {"protocol": PROTOCOL, "inputs": hashes, "cases": 129, "gold": 164,
                "methods": len(summary),
                "sources": {str(p.relative_to(e.inputs.ROOT)): e.norm.sha256(p) for p in sources},
                "outputs": {name: e.norm.sha256(OUT / name) for name in ("cases.jsonl", "summary.json")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_report(summary, rows)
    print(f"COMPLETE {len(summary)} methods")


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
