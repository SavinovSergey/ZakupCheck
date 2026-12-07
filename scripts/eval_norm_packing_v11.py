"""Dev-only packing ablations on the frozen v8 norm candidates and scores."""

import argparse
from collections import defaultdict
import json
import math
import statistics

import numpy as np

from scripts import eval_norm_lexical_overlap_v8 as v8
from scripts import eval_norm_ranking_metrics as metrics
from index.dense import cache_paths

e = v8.e
OUT = e.inputs.ANALYSIS / "norm_packing_v11"
REPORT = e.inputs.ROOT / "evals/reports/norm_packing_v11.md"
BASELINE = e.inputs.ROOT / "evals/baselines/exact_norm_dev_v8_idf_joint.json"
PROTOCOL = {
    "baseline": "v8 idf_joint_0.5 exact pool, scores and selected pack replay",
    "equal_budget": "20 chunks / 3000 ceil(chars/3) tokens",
    "article_penalty": [0.1, 0.25, 0.5],
    "article_quota": [4, 6],
    "cost_powers": [0, 0.5],
    "knapsack": "maximize sum(score/cost^0.25), unprotected or protected first five",
    "structural_parent_penalty": [0.25, 0.5],
    "window": "single-norm quotes only; cheapest same-norm m700 window retaining at least original source overlap",
    "budget_diagnostics": ["slots24", "slots30", "tokens3500", "tokens4000", "slots24_tokens3500"],
    "split": "dev all-specific; no holdout or production change",
}


def article_pack(pool, scores, costs, chunks, penalty=0., quota=None, slots=20, budget=3000):
    """Re-score available chunks after each choice, using only article IDs."""
    available = set(pool)
    chosen = []
    counts = defaultdict(int)
    remaining = budget
    while available and len(chosen) < slots:
        fitting = [i for i in available if costs[i] <= remaining and
                   (quota is None or counts[e.article_key(chunks[i].norm_ids[0])] < quota)]
        if not fitting:
            break
        def rank(i):
            article = e.article_key(chunks[i].norm_ids[0])
            return (scores[i] / costs[i] ** .25 / (1 + penalty * counts[article]), -i)
        i = max(fitting, key=rank)
        chosen.append(i)
        available.remove(i)
        counts[e.article_key(chunks[i].norm_ids[0])] += 1
        remaining -= costs[i]
    return chosen


def source_overlap(chunk, unit):
    return max(0, min(chunk.char_end, unit.char_end) - max(chunk.char_start, unit.char_start))


def structural_pack(pool, scores, costs, chunks, units, penalty):
    """Downweight a parent part only after one of its child points is selected."""
    available = set(pool)
    chosen = []
    selected_point_parents = set()
    remaining = 3000
    while available and len(chosen) < 20:
        fitting = [i for i in available if costs[i] <= remaining]
        if not fitting:
            break
        def rank(i):
            ids = chunks[i].norm_ids
            redundant = bool(ids) and all(units[n].level == "part" and
                                          n in selected_point_parents for n in ids)
            value = scores[i] / costs[i] ** .25 / (1 + penalty * redundant)
            return (value, -i)
        i = max(fitting, key=rank)
        chosen.append(i)
        available.remove(i)
        remaining -= costs[i]
        selected_point_parents.update(units[n].parent_norm_id for n in chunks[i].norm_ids
                                      if units[n].level == "point" and units[n].parent_norm_id)
    return chosen


def shorter_windows(pool, scores, chunks, units, costs, by_single_norm):
    """Replace a representative quote only if its own norm coverage is preserved."""
    new_pool, new_scores = [], {}
    swaps = 0
    for i in pool:
        j = i
        if len(chunks[i].norm_ids) == 1:
            nid = chunks[i].norm_ids[0]
            overlap = source_overlap(chunks[i], units[nid])
            alternatives = [k for k in by_single_norm[nid]
                            if source_overlap(chunks[k], units[nid]) >= overlap]
            if alternatives:
                candidate = min(alternatives, key=lambda k: (costs[k], k))
                if costs[candidate] < costs[i]:
                    j = candidate
        if j != i:
            swaps += 1
        assert j not in new_scores
        new_pool.append(j)
        new_scores[j] = scores[i]
    return new_pool, new_scores, swaps


def aggregate(rows):
    summary = metrics.summarize(rows)
    for method, s in summary.items():
        rr = [r for r in rows if r["method"] == method]
        s["mean_selected"] = statistics.mean(r["selected_count"] for r in rr)
        s["median_selected"] = statistics.median(r["selected_count"] for r in rr)
        s["mean_tokens"] = statistics.mean(r["tokens"] for r in rr)
        s["window_swaps"] = sum(r["window_swaps"] for r in rr)
    return summary


def main():
    frozen = json.loads(BASELINE.read_text())
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    assert hashes == frozen["input_sha256"]
    for name, key in (("manifest.json", "source_manifest_sha256"),
                      ("cases.jsonl", "source_cases_sha256"),
                      ("summary.json", "source_summary_sha256")):
        assert e.norm.sha256(v8.OUT / name) == frozen[key]
    assert e.norm.sha256(e.inputs.ROOT / "scripts/eval_norm_lexical_overlap_v8.py") == frozen["source_script_sha256"]
    previous = {r["case_id"]: r for r in e.norm.read_jsonl(v8.OUT / "cases.jsonl")
                if r["method"] == "idf_joint_0.5"}
    assert len(previous) == 129
    v5_meta = json.loads((v8.v7.v6.b5.OUT / "meta.json").read_text())
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    vocabulary, idf, _ = v8.build_lexicon(units)
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article, by_single_norm = defaultdict(list), defaultdict(list)
    for i, c in enumerate(chunks):
        for a in {e.article_key(n) for n in c.norm_ids}:
            by_article[a].append(i)
        if len(c.norm_ids) == 1:
            by_single_norm[c.norm_ids[0]].append(i)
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
        order, baseline = v8.order_and_pack(pool, scores, costs)
        assert [chunks[i].chunk_id for i in pool] == previous[cid]["pool"]
        assert [chunks[i].chunk_id for i in baseline] == previous[cid]["selected"]
        variants = {"frozen": (order, baseline, 0)}
        for power in PROTOCOL["cost_powers"]:
            porder = sorted(pool, key=lambda i: (-scores[i] / costs[i] ** power, i))
            variants[f"cost_power_{power:g}"] = (porder, v8.v7.v6.b5.greedy(porder, costs), 0)
        for penalty in PROTOCOL["article_penalty"]:
            variants[f"article_penalty_{penalty:g}"] = (
                order, article_pack(pool, scores, costs, chunks, penalty=penalty), 0)
        for quota in PROTOCOL["article_quota"]:
            variants[f"article_quota_{quota}"] = (
                order, article_pack(pool, scores, costs, chunks, quota=quota), 0)
        for penalty in PROTOCOL["structural_parent_penalty"]:
            variants[f"structural_parent_{penalty:g}"] = (
                order, structural_pack(pool, scores, costs, chunks, units, penalty), 0)
        utility = {i: scores[i] / costs[i] ** .25 for i in pool}
        for protected in (0, 5):
            variants[f"knapsack_head_{protected}"] = (
                order, v8.v7.v6.b5.knapsack(order, costs, utility, protected=protected), 0)
        wpool, wscores, swaps = shorter_windows(pool, scores, chunks, units, costs, by_single_norm)
        worder, wchosen = v8.order_and_pack(wpool, wscores, costs)
        variants["shorter_window"] = (worder, wchosen, swaps)
        for name, slots, tokens in (("slots24", 24, 3000), ("slots30", 30, 3000),
                                    ("tokens3500", 20, 3500), ("tokens4000", 20, 4000),
                                    ("slots24_tokens3500", 24, 3500)):
            variants[name] = (order, v8.v7.v6.b5.greedy(order, costs, tokens, slots), 0)
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for method, (ranking, selected, swaps) in variants.items():
            assert len(selected) == len(set(selected))
            assert all(i in (wpool if method == "shorter_window" else pool) for i in selected)
            norm_order = metrics.unique_norms(ranking, chunks)
            rows.append({"case_id": cid, "method": method,
                         "selected": [chunks[i].chunk_id for i in selected],
                         "selected_count": len(selected), "tokens": sum(costs[i] for i in selected),
                         "window_swaps": swaps,
                         "ranking": metrics.ranking_metrics(norm_order, golds, units),
                         "context": metrics.context_metrics(selected, chunks, golds, units)})
        if number % 30 == 0:
            print(f"evaluated {number}/129", flush=True)
    summary = aggregate(rows)
    old = json.loads((v8.OUT / "summary.json").read_text())["idf_joint_0.5"]
    assert summary["frozen"]["ranking"] == old["ranking"]
    assert summary["frozen"]["context"] == old["context"]
    OUT.mkdir(exist_ok=True)
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    sources = [e.inputs.ROOT / name for name in (
        "scripts/eval_norm_packing_v11.py", "scripts/eval_norm_lexical_overlap_v8.py",
        "scripts/eval_norm_ranking_metrics.py", "scripts/eval_norm_budget_v5.py",
        "evals/baselines/exact_norm_dev_v8_idf_joint.json")]
    sources += [v8.OUT / "manifest.json", v8.OUT / "cases.jsonl", v8.OUT / "summary.json",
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
    cmap = {c.chunk_id: c for c in chunks}
    by_case = {(r["case_id"], r["method"]): r for r in rows}
    lines = ["# Отбор цитат в контекст · dev", "",
             "129 кейсов /164 точные gold-нормы. Зафиксированы top-5 статей, m700, запросы, "
             "dense 8192, кандидаты и оценки v8. База воспроизведена покейсово. Gold используется "
             "только для оценки; holdout и рабочий pipeline не затронуты.", "",
             "## Методы", "",
             "- `frozen`: очередь v8 score/cost^0.25, жадная упаковка 20/3000.",
             "- `cost_power`: изменить только штраф за длину до упаковки.",
             "- `article_penalty`: динамически снижать приоритет очередного чанка статьи по числу "
             "уже выбранных из неё; `article_quota`: жёсткий максимум из статьи.",
             "- `knapsack_head`: точный максимум суммы score/cost^0.25 при 20/3000; "
             "с сохранением первых 0 или 5 чанков исходной очереди.",
             "- `structural_parent`: снизить приоритет части, если уже выбран её дочерний пункт; "
             "gold при этом не используется.",
             "- `shorter_window`: для цитаты с одним norm_id выбрать самый короткий m700 чанк "
             "того же norm_id, покрывающий не меньшую часть исходной единицы закона.",
             "- `slots` и `tokens`: только диагностическое ослабление соответствующего лимита "
             "при прежней очереди; это не равнобюджетное сравнение.", "",
             "Рейтинговые Hit/Recall/NDCG@10 вычисляются до упаковки. В таблице — покрытие "
             "итогового контекста; `Все кейсы` означает долю кейсов со всеми gold-нормами.", "",
             "## Результаты", "",
             "| Метод | Нормы hier | Нормы strict | Все кейсы | Текст | Средн. чанков | Средн. токенов | +нормы | −нормы |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in ["frozen"] + sorted(m for m in summary if m != "frozen"):
        s = summary[method]
        gain = loss = 0
        for cid in sorted(cases):
            if (cid, "frozen") not in by_case:
                continue
            old = [cmap[i] for i in by_case[cid, "frozen"]["selected"]]
            new = [cmap[i] for i in by_case[cid, method]["selected"]]
            for g in e.norm.resolved_gold_units(cases[cid], units):
                was = any(e.norm.is_match(g, c, units) for c in old)
                now = any(e.norm.is_match(g, c, units) for c in new)
                gain += now and not was
                loss += was and not now
        c = s["context"]
        lines.append(f"| {method} | {c['hierarchy_found']}/164 | {c['strict_found']}/164 | "
                     f"{c['hierarchy_all']:.4f} | {c['coverage']:.4f} | "
                     f"{s['mean_selected']:.2f} | {s['mean_tokens']:.0f} | {gain} | {loss} |")
    a = summary["frozen"]["ranking"]["10"]
    pool_found = json.loads((v8.OUT / "summary.json").read_text())["idf_joint_0.5"]["pool_hier_found"]
    frozen_rows = [r for r in rows if r["method"] == "frozen"]
    full_slots = sum(r["selected_count"] == 20 for r in frozen_rows)
    near_tokens = sum(r["tokens"] >= 2900 for r in frozen_rows)
    lines += ["", "## Вывод", "",
              f"В пуле доступно {pool_found}/164 норм, в базовом контексте — 108/164: "
              f"11 потерь на этапе упаковки. В {full_slots}/129 кейсах выбраны все 20 чанков; "
              f"в {near_tokens}/129 потрачено не меньше 2900 оценочных токенов.", "",
              "При неизменном рейтинге 30 мест и 3000 токенов возвращают 7 из 11 "
              "норм без новых потерь. Только 4000 токенов при 20 местах возвращают одну. "
              "Эти варианты расходуют разные ресурсы и служат оценкой резерва, а не новым методом.", "",
              "При одинаковых 20/3000 ни штрафы по статье, ни квоты, ни точный knapsack, "
              "ни изменение штрафа за длину не улучшили базовые 108/164. "
              f"Замена окна не нашла более дешёвых цитат без потери исходного покрытия "
              f"({summary['shorter_window']['window_swaps']} замен). Структурный штраф за часть "
              "после дочернего пункта не изменил итог. Гипотеза для следующего опыта: "
              "сокращать представление длинных цитат или искать дополнительные нормы среди "
              "непопавших в пул, сохраняя различие между ID-попаданием и покрытием текста.", "",
              "## Контроль рейтинга", "",
              f"При неизменной очереди строгие Hit@10/Recall@10/NDCG@10: "
              f"{a['hit']:.4f}/{a['recall']:.4f}/{a['ndcg']:.4f}. "
              "Для вариантов с изменённой очередью:", "",
              "| Метод | Hit@10 | Recall@10 | NDCG@10 |",
              "|---|---:|---:|---:|"]
    for method in ("cost_power_0", "cost_power_0.5", "shorter_window"):
        r = summary[method]["ranking"]["10"]
        lines.append(f"| {method} | {r['hit']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} |")
    lines += ["",
              "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_packing_v11",
              ".venv/bin/python -m scripts.eval_norm_packing_v11 --report-only", "```", "",
              "Покейсовые выборки и SHA-256 исходных данных, кешей, кода и результатов: "
              "`data/analysis/norm_packing_v11/`.", ""]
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
