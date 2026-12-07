"""Dev-only citation bundles with frozen norm scores and a 3000-token context."""

import argparse
from collections import defaultdict
import json
import math
import statistics

import numpy as np

from scripts import eval_norm_lexical_overlap_v8 as v8
from scripts import eval_norm_fragment_diversity_v10 as v10
from scripts import eval_norm_packing_v11 as v11
from scripts import eval_norm_ranking_metrics as metrics
from index.dense import cache_paths

e = v8.e
OUT = e.inputs.ANALYSIS / "norm_evidence_bundles_v12"
REPORT = e.inputs.ROOT / "evals/reports/norm_evidence_bundles_v12.md"
BASELINE = e.inputs.ROOT / "evals/baselines/exact_norm_dev_v8_idf_joint.json"
PROTOCOL = {
    "baseline": "v8 idf_joint_0.5 exact pool, scores and context replay",
    "proposals": "v10 dense_proposals and equal-depth control, saved pools replayed",
    "blocks": "same-article source-ordered quotes; verbose/compact norm labels; no quote text removed",
    "block_max_tokens": [350, 700, 1000],
    "budget": 3000, "max_blocks": 20,
    "cost": "ceil(characters of rendered blocks/3), including labels and article heading",
    "selection": "greedy fixed v8 score/cost^0.25 order; accept quote if repacked blocks fit",
    "split": "dev all-specific; gold only after selection; no holdout or production change",
}


def quote_label(chunk, article, compact=False):
    suffixes = [nid.split(":" + article, 1)[-1].lstrip(":") for nid in chunk.norm_ids]
    if compact:
        suffixes = [s.replace("ch.", "ч").replace(":p.", "п").replace(":", "")
                    or "ст" for s in suffixes]
        return "[" + ",".join(suffixes) + "]" + chunk.text.strip()
    return "[" + "; ".join(s.replace(":", " ") or article for s in suffixes) + "] " + chunk.text.strip()


def make_blocks(selected, chunks, article_order, max_tokens, compact=False):
    """Render exact retrieved text; group only quotes from the same article."""
    groups = defaultdict(list)
    for i in selected:
        groups[e.article_key(chunks[i].norm_ids[0])].append(i)
    blocks = []
    for article in article_order:
        if article not in groups:
            continue
        current_ids, current_quotes = [], []
        heading = ("Ст." if compact else "Статья ") + article.removeprefix("art.") + "\n"
        separator = "\n" if compact else "\n\n"
        for i in sorted(groups[article], key=lambda j: (chunks[j].char_start, j)):
            quote = quote_label(chunks[i], article, compact)
            proposed = current_quotes + [quote]
            rendered = heading + separator.join(proposed)
            if current_quotes and math.ceil(len(rendered) / 3) > max_tokens:
                text = heading + separator.join(current_quotes)
                blocks.append({"article": article, "quote_indices": current_ids,
                               "text": text, "tokens": math.ceil(len(text) / 3)})
                current_ids, current_quotes = [], []
            current_ids.append(i)
            current_quotes.append(quote)
        if current_quotes:
            text = heading + separator.join(current_quotes)
            tokens = math.ceil(len(text) / 3)
            if tokens > max_tokens:
                raise ValueError(f"single quote exceeds block cap: {article} {tokens}")
            blocks.append({"article": article, "quote_indices": current_ids,
                           "text": text, "tokens": tokens})
    assert set(i for block in blocks for i in block["quote_indices"]) == set(selected)
    assert len(set(i for block in blocks for i in block["quote_indices"])) == len(selected)
    return blocks


def bundle_pack(order, chunks, articles, max_tokens, budget=3000, max_blocks=20,
                compact=False):
    selected, blocks = [], []
    for i in order:
        proposed = make_blocks(selected + [i], chunks, articles, max_tokens, compact)
        if len(proposed) <= max_blocks and sum(b["tokens"] for b in proposed) <= budget:
            selected.append(i)
            blocks = proposed
    return selected, blocks


def aggregate(rows):
    result = metrics.summarize(rows)
    for method, s in result.items():
        rr = [r for r in rows if r["method"] == method]
        s["pool_hier_found"] = sum(r["pool_hier_found"] for r in rr)
        s["mean_quotes"] = statistics.mean(r["quote_count"] for r in rr)
        s["mean_blocks"] = statistics.mean(r["block_count"] for r in rr)
        s["mean_tokens"] = statistics.mean(r["tokens"] for r in rr)
        s["max_tokens"] = max(r["tokens"] for r in rr)
    return result


def main():
    frozen = json.loads(BASELINE.read_text())
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    assert hashes == frozen["input_sha256"]
    assert e.norm.sha256(v8.OUT / "cases.jsonl") == frozen["source_cases_sha256"]
    assert e.norm.sha256(v8.OUT / "summary.json") == frozen["source_summary_sha256"]
    for predecessor in (v10, v11):
        manifest = json.loads((predecessor.OUT / "manifest.json").read_text())
        assert manifest["inputs"] == hashes
        for name, digest in manifest["sources"].items():
            assert e.norm.sha256(e.inputs.ROOT / name) == digest, name
        for name, digest in manifest["outputs"].items():
            assert e.norm.sha256(predecessor.OUT / name) == digest, name
    old_v8 = {r["case_id"]: r for r in e.norm.read_jsonl(v8.OUT / "cases.jsonl")
              if r["method"] == "idf_joint_0.5"}
    old_v10 = {(r["case_id"], r["method"]): r
               for r in e.norm.read_jsonl(v10.OUT / "cases.jsonl")
               if r["method"] in ("dense_proposals", "dense_proposals_depth")}
    old_v11 = {(r["case_id"], r["method"]): r
               for r in e.norm.read_jsonl(v11.OUT / "cases.jsonl")
               if r["method"] in ("frozen", "slots30")}
    assert len(old_v8) == 129 and len(old_v10) == 258 and len(old_v11) == 258
    v5_meta = json.loads((v8.v7.v6.b5.OUT / "meta.json").read_text())
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    vocabulary, idf, _ = v8.build_lexicon(units)
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    index = {c.chunk_id: i for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, c in enumerate(chunks):
        for a in {e.article_key(n) for n in c.norm_ids}:
            by_article[a].append(i)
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
        reps = v8.v7.representatives(chunks, indices, lexical, articles)
        base_scores = v8.norm_fusion(chunks, indices, dense, lexical, reps)
        base_order = v8.v7.ranked(base_scores)
        base_pool = base_order[:40]
        overlap = v8.overlap_scores(views["argument"], reps, vocabulary, idf, True)
        quote_overlap = {i: 0. for i in base_scores}
        for nid, i in reps.items():
            quote_overlap[i] = max(quote_overlap[i], overlap[nid])
        proposals = [i for i in sorted(quote_overlap, key=lambda i: (-quote_overlap[i], i))
                     if quote_overlap[i] > 0 and i not in base_pool][:10]
        pool = base_pool + proposals
        scores = v8.add_overlap(base_scores, quote_overlap, .5)
        assert [chunks[i].chunk_id for i in pool] == old_v8[cid]["pool"]
        pools = {"base": pool}
        for method in ("dense_proposals", "dense_proposals_depth"):
            pools[method] = [index[x] for x in old_v10[cid, method]["pool"]]
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for pool_name, candidate_pool in pools.items():
            order = sorted(candidate_pool, key=lambda i: (-scores[i] / costs[i] ** .25, i))
            variants = {}
            if pool_name == "base":
                variants["frozen"] = (v8.v7.v6.b5.greedy(order, costs), None)
                variants["unbundled_slots30"] = (v8.v7.v6.b5.greedy(order, costs, slots=30), None)
            if pool_name == "dense_proposals":
                variants["dense_unbundled"] = (v8.v7.v6.b5.greedy(order, costs), None)
            for block_max in (PROTOCOL["block_max_tokens"] if pool_name == "base" else (700,)):
                variants[f"{pool_name}_bundle_{block_max}"] = bundle_pack(order, chunks, articles, block_max)
            for block_max in PROTOCOL["block_max_tokens"] if pool_name != "dense_proposals_depth" else (700,):
                variants[f"{pool_name}_compact_{block_max}"] = bundle_pack(
                    order, chunks, articles, block_max, compact=True)
            for method, (selected, blocks) in variants.items():
                if blocks is None:
                    token_count = sum(costs[i] for i in selected)
                    block_count = len(selected)
                    block_trace = []
                else:
                    token_count = sum(b["tokens"] for b in blocks)
                    block_count = len(blocks)
                    block_trace = [{"article": b["article"], "chunk_ids": [chunks[i].chunk_id
                                    for i in b["quote_indices"]], "text": b["text"],
                                    "tokens": b["tokens"]} for b in blocks]
                assert token_count <= 3000 and block_count <= (30 if method == "unbundled_slots30" else 20)
                if method == "frozen":
                    assert [chunks[i].chunk_id for i in selected] == old_v8[cid]["selected"]
                if method in ("frozen", "unbundled_slots30"):
                    assert [chunks[i].chunk_id for i in selected] == old_v11[cid, "frozen" if method == "frozen" else "slots30"]["selected"]
                if method == "dense_unbundled":
                    assert [chunks[i].chunk_id for i in selected] == old_v10[cid, "dense_proposals"]["selected"]
                rows.append({"case_id": cid, "method": method,
                             "selected": [chunks[i].chunk_id for i in selected],
                             "blocks": block_trace, "quote_count": len(selected),
                             "block_count": block_count, "tokens": token_count,
                             "ranking": metrics.ranking_metrics(metrics.unique_norms(order, chunks), golds, units),
                             "context": metrics.context_metrics(selected, chunks, golds, units),
                             "pool_hier_found": sum(any(e.norm.is_match(g, chunks[i], units)
                                                       for i in candidate_pool) for g in golds)})
        if number % 30 == 0:
            print(f"evaluated {number}/129", flush=True)
    summary = aggregate(rows)
    old_summary = json.loads((v8.OUT / "summary.json").read_text())["idf_joint_0.5"]
    assert summary["frozen"]["ranking"] == old_summary["ranking"]
    assert summary["frozen"]["context"] == old_summary["context"]
    OUT.mkdir(exist_ok=True)
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    sources = [e.inputs.ROOT / name for name in (
        "scripts/eval_norm_evidence_bundles_v12.py", "scripts/eval_norm_lexical_overlap_v8.py",
        "scripts/eval_norm_fragment_diversity_v10.py", "scripts/eval_norm_packing_v11.py",
        "scripts/eval_norm_ranking_metrics.py", "evals/baselines/exact_norm_dev_v8_idf_joint.json")]
    sources += [v8.OUT / "cases.jsonl", v8.OUT / "summary.json",
                v10.OUT / "manifest.json", v10.OUT / "cases.jsonl", v10.OUT / "summary.json",
                v11.OUT / "manifest.json", v11.OUT / "cases.jsonl", v11.OUT / "summary.json",
                v8.v7.v6.b5.OUT / "meta.json", e.DIR / "results.meta.json", raw_path]
    sources += sorted(used_files)
    manifest = {"protocol": PROTOCOL, "inputs": hashes, "cases": 129, "gold": 164,
                "methods": len(summary),
                "sources": {str(p.relative_to(e.inputs.ROOT)): e.norm.sha256(p) for p in sources},
                "outputs": {name: e.norm.sha256(OUT / name) for name in ("cases.jsonl", "summary.json")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_report(summary, rows, cases, chunks, units)
    print(f"COMPLETE {len(summary)} methods")


def write_report(summary, rows, cases, chunks, units):
    by_case = {(r["case_id"], r["method"]): r for r in rows}
    cmap = {c.chunk_id: c for c in chunks}
    index = {c.chunk_id: i for i, c in enumerate(chunks)}
    order = ("frozen", "unbundled_slots30", "base_bundle_350", "base_bundle_700",
             "base_bundle_1000", "base_compact_350", "base_compact_700", "base_compact_1000",
             "dense_unbundled", "dense_proposals_bundle_700",
             "dense_proposals_compact_350", "dense_proposals_compact_700",
             "dense_proposals_compact_1000", "dense_proposals_depth_bundle_700",
             "dense_proposals_depth_compact_700")
    lines = ["# Блоки цитат внутри статьи · dev", "",
             "129 кейсов /164 точные gold-нормы. Top-5 статей, m700, запросы, оценки "
             "кандидатов и общий бюджет 3000 оценочных токенов зафиксированы. "
             "Gold используется только после отбора; holdout и рабочий pipeline не затронуты.", "",
             "Цитаты из одной статьи объединяются в блоки до 350/700/1000 оценочных токенов. "
             "Вариант `compact` сокращает формат меток и разделителей. Каждая цитата сохраняет "
             "дословный текст и метку нормы; в стоимость включены "
             "метки, разделители и заголовки статей. Проверяется максимум 20 блоков и 3000 токенов. "
             "Оценка покрытия берётся по исходным m700-чанкам, без искусственного расширения "
             "непрерывного диапазона между несмежными цитатами.", "",
             "`dense_proposals` — сохранённый пул v10; `depth` — контроль такой же глубины "
             "исходного рейтинга. Ранжирование цитат остаётся v8; генератор не оценивался.", "",
             "## Результаты", "",
             "| Метод | Пул hier | Контекст hier | Контекст strict | Все кейсы | Текст | Средн. цитат | Средн. блоков | Средн. токенов | +нормы | −нормы |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in order:
        s = summary[method]
        gain = loss = 0
        for cid in sorted({r["case_id"] for r in rows}):
            old = [cmap[i] for i in by_case[cid, "frozen"]["selected"]]
            new = [cmap[i] for i in by_case[cid, method]["selected"]]
            for g in e.norm.resolved_gold_units(cases[cid], units):
                was = any(e.norm.is_match(g, c, units) for c in old)
                now = any(e.norm.is_match(g, c, units) for c in new)
                gain += now and not was
                loss += was and not now
        c = s["context"]
        lines.append(f"| {method} | {s['pool_hier_found']}/164 | {c['hierarchy_found']}/164 | "
                     f"{c['strict_found']}/164 | {c['hierarchy_all']:.4f} | {c['coverage']:.4f} | "
                     f"{s['mean_quotes']:.2f} | {s['mean_blocks']:.2f} | {s['mean_tokens']:.0f} | "
                     f"{gain} | {loss} |")
    best = "dense_proposals_compact_700"
    sample = [r for r in rows if r["method"] == best]
    near_budget = sum(r["tokens"] >= 2950 for r in sample)
    max_blocks = max(r["block_count"] for r in sample)
    article_rankings = e.inputs.load_inputs()[2]
    baseline_overflow = sum(sum(b["tokens"] for b in make_blocks(
        [index[x] for x in by_case[cid, "frozen"]["selected"]], chunks,
        article_rankings[cid][:5], 700, compact=True)) > 3000
        for cid in sorted({r["case_id"] for r in rows}))
    changes = []
    for cid in sorted({r["case_id"] for r in rows}):
        old = [cmap[x] for x in by_case[cid, "frozen"]["selected"]]
        new = [cmap[x] for x in by_case[cid, best]["selected"]]
        for gold in e.norm.resolved_gold_units(cases[cid], units):
            was = any(e.norm.is_match(gold, c, units) for c in old)
            now = any(e.norm.is_match(gold, c, units) for c in new)
            if was != now:
                changes.append(("+" if now else "−", cid, gold.norm_id))
    lines += ["", "## Разбор результата", "",
              "При одинаковых 3000 оценочных токенах компактные блоки из исходного пула "
              "дают 111/164, а из расширенного dense-пула — 112/164 против 108/164 у базы. "
              "Контроль той же глубины без dense даёт 110/164. Это небольшой прирост; "
              "диагностический вариант без объединения, но с 30 отдельными местами даёт 115/164.", "",
              f"В лучшем варианте не больше {max_blocks} блоков на кейс, а в "
              f"{near_budget}/129 кейсах потрачено не меньше 2950/3000 токенов. "
              f"Даже исходный набор цитат после добавления коротких меток не поместился бы "
              f"в {baseline_overflow}/129 кейсах. Потеря относительно базы связана с этой "
              "стоимостью оформления, а не с новой оценкой релевантности.", "",
              "Изменения относительно базы в лучшем варианте:", ""]
    lines += [f"- {sign} `{cid}` — `{nid}`" for sign, cid, nid in changes]
    lines += ["", "Тексты цитат не сокращались. Поэтому результат показывает эффект упаковки "
              "и оформления, но не качество будущего ответа генератора; перед заменой рабочего "
              "контекста нужна отдельная проверка полноты и цитирования.", ""]
    lines += ["", "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_evidence_bundles_v12",
              ".venv/bin/python -m scripts.eval_norm_evidence_bundles_v12 --report-only", "```", "",
              "Покейсовые списки цитат, фактический текст блоков и SHA-256 исходных данных "
              "сохранены в `data/analysis/norm_evidence_bundles_v12/`.", ""]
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
    _, cases, _, chunks, units, _ = e.inputs.load_inputs()
    write_report(summary, rows, cases, chunks, units)
    print("VERIFIED_REPORT_REPLAY_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    replay() if parser.parse_args().report_only else main()
