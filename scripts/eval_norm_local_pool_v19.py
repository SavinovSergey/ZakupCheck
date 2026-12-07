"""Dev-only fixed-size pool comparison; uses frozen vectors and article top-5."""
from collections import Counter, defaultdict
import json
import math
import statistics

import numpy as np

from scripts import eval_query_features_v14 as v
from index.dense import cache_paths

e = v.e
ROOT = v.ROOT
OUT = e.inputs.ANALYSIS / "norm_local_pool_v19"
FROZEN = e.inputs.ANALYSIS / "query_relations_v15"
METHODS = ("baseline", "depth", "local3", "local5", "local3_underrep")


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def build_pool(base, baseline, order, local, articles, k, underrep=False):
    target = len(baseline)
    chosen = list(base)
    seen = set(chosen)
    article_order = list(articles)
    if underrep:
        counts = Counter(a for a in articles for i in base if i in local[a])
        article_order.sort(key=lambda a: (counts[a], articles.index(a)))
    for rank in range(k):
        for article in article_order:
            if rank < len(local[article]):
                candidate = local[article][rank]
                if candidate not in seen and len(chosen) < target:
                    chosen.append(candidate)
                    seen.add(candidate)
    for candidate in list(baseline[40:]) + order:
        if len(chosen) == target:
            break
        if candidate not in seen:
            chosen.append(candidate)
            seen.add(candidate)
    assert len(chosen) == target == len(seen)
    return chosen


def main():
    OUT.mkdir(exist_ok=True)
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    frozen_manifest = json.loads((FROZEN / "manifest.json").read_text())
    assert hashes == frozen_manifest["inputs"]
    expected = {r["case_id"]: r for r in e.norm.read_jsonl(FROZEN / "norm_cases.jsonl")
                if r["method"] == "baseline"}
    expected30 = {r["case_id"]: r for r in e.norm.read_jsonl(FROZEN / "norm_cases_slots30.jsonl")
                  if r["method"] == "baseline"}
    assert len(expected) == len(expected30) == 129
    meta = json.loads((v.v8.v7.v6.b5.OUT / "meta.json").read_text())
    original = json.loads((e.DIR / "results.meta.json").read_text())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    vocab, idf, _ = v.v8.build_lexicon(units)
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for article in {e.article_key(n) for n in chunk.norm_ids}:
            by_article[article].append(i)
    rows = []
    for number, query in enumerate(queries, 1):
        cid = query["case_id"]
        if cid not in expected:
            continue
        saved_path = e.DIR / f"case_{cid}.json"
        assert e.norm.sha256(saved_path) == original["case_sha256"][saved_path.name]
        saved = json.loads(saved_path.read_text())
        vectors = []
        for text in saved["query_views"]["full"]:
            name = e.digest([original["manifest"]["inputs"]["model"], 8192,
                             e.DENSE_QUERY_PREFIX, text]) + ".npy"
            path = e.DIR / "embeddings" / name
            assert e.norm.sha256(path) == meta["query_vectors_sha256"][name]
            vectors.append(np.load(path, allow_pickle=False))
        dense = (raw @ e.normalize(np.stack(vectors)).T).max(axis=1)
        lexical = bm25.get_scores(e.tokenize(query["blind_query"]))
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        reps = v.v8.v7.representatives(chunks, indices, lexical, articles)
        view = v.qf.prepare(query["blind_query"])
        baseline, scores = v.make_pool(chunks, indices, dense, lexical, reps,
                                       view["argument"], vocab, idf)
        base = v.v8.v7.ranked(v.v8.norm_fusion(chunks, indices, dense, lexical, reps))[:40]
        assert baseline[:40] == base
        order = v.v8.v7.ranked(scores)
        local = {}
        for article in articles:
            candidates = {i for nid, i in reps.items() if e.article_key(nid) == article}
            local[article] = sorted(candidates, key=lambda i: (-scores[i], i))
        pools = {
            "baseline": baseline,
            "depth": order[:len(baseline)],
            "local3": build_pool(base, baseline, order, local, articles, 3),
            "local5": build_pool(base, baseline, order, local, articles, 5),
            "local3_underrep": build_pool(base, baseline, order, local, articles, 3, True),
        }
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for method, pool in pools.items():
            ranked, selected = v.v8.order_and_pack(pool, scores, costs)
            if method == "baseline":
                assert [chunks[i].chunk_id for i in pool] == expected[cid]["pool"], cid
                assert [chunks[i].chunk_id for i in selected] == expected[cid]["selected"], cid
                assert [chunks[i].chunk_id for i in ranked] == expected[cid]["chunk_order"], cid
            for slots in (20, 30):
                chosen = selected if slots == 20 else v.v8.v7.v6.b5.greedy(ranked, costs, slots=30)
                assert len(chosen) <= slots and sum(costs[i] for i in chosen) <= 3000
                if method == "baseline" and slots == 30:
                    assert [chunks[i].chunk_id for i in chosen] == expected30[cid]["selected"], cid
                found = [g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units)
                                                         for i in chosen)]
                pool_found = [g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units)
                                                              for i in pool)]
                norm_order = v.metrics.unique_norms(ranked, chunks)
                rows.append(dict(case_id=cid, case_group_id=cases[cid]["case_group_id"],
                                 method=method, slots=slots, pool=[chunks[i].chunk_id for i in pool],
                                 selected=[chunks[i].chunk_id for i in chosen],
                                 found=found, pool_found=pool_found,
                                 ranking=v.metrics.ranking_metrics(norm_order, golds, units),
                                 context=v.metrics.context_metrics(chosen, chunks, golds, units),
                                 tokens=sum(costs[i] for i in chosen)))
        if number % 25 == 0:
            print(f"processed {number}/137", flush=True)
    assert len(rows) == 129 * len(METHODS) * 2
    by_key = {(r["case_id"], r["method"], r["slots"]): r for r in rows}
    summary = {}
    for method in METHODS:
        for slots in (20, 30):
            subset = [r for r in rows if r["method"] == method and r["slots"] == slots]
            gain, loss, pool_gain, pool_loss = [], [], [], []
            for r in subset:
                before = by_key[r["case_id"], "baseline", slots]
                gain += [(r["case_id"], n) for n in sorted(set(r["found"]) - set(before["found"]))]
                loss += [(r["case_id"], n) for n in sorted(set(before["found"]) - set(r["found"]))]
                pool_gain += [(r["case_id"], n) for n in sorted(set(r["pool_found"]) - set(before["pool_found"]))]
                pool_loss += [(r["case_id"], n) for n in sorted(set(before["pool_found"]) - set(r["pool_found"]))]
            summary[f"{method}_{slots}"] = dict(
                found=sum(len(r["found"]) for r in subset),
                strict_found=sum(r["context"]["strict_found"] for r in subset),
                coverage=statistics.mean(r["context"]["coverage"] for r in subset),
                pool_found=sum(len(r["pool_found"]) for r in subset),
                all_cases=sum(len(r["found"]) == len(e.norm.resolved_gold_units(cases[r["case_id"]], units))
                              for r in subset),
                ranking={str(k): {metric: statistics.mean(r["ranking"][str(k)][metric] for r in subset)
                                  for metric in ("hit", "recall", "ndcg")} for k in (3, 5, 10)},
                gains=sorted(gain), losses=sorted(loss),
                pool_gains=sorted(pool_gain), pool_losses=sorted(pool_loss),
                changed_cases=sum(r["selected"] != by_key[r["case_id"], "baseline", slots]["selected"]
                                  for r in subset),
                median_pool=statistics.median(len(r["pool"]) for r in subset))
    assert summary["baseline_20"]["found"] == 108
    assert summary["baseline_20"]["pool_found"] == 119
    assert summary["baseline_30"]["found"] == 115
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    save(OUT / "summary.json", summary)
    save(OUT / "manifest.json", dict(
        methods=METHODS, input_sha256=hashes, article_top=5, pool_size="same per case",
        slots=[20, 30], token_budget=3000,
        source_sha256={"frozen_cases": e.norm.sha256(FROZEN / "norm_cases.jsonl"),
                       "frozen_cases_slots30": e.norm.sha256(FROZEN / "norm_cases_slots30.jsonl"),
                       "raw_vectors": e.norm.sha256(raw_path),
                       "script": e.norm.sha256(ROOT / "scripts/eval_norm_local_pool_v19.py")},
        outputs={name: e.norm.sha256(OUT / name) for name in ("cases.jsonl", "summary.json")}))
    report(summary)
    print(OUT / "summary.json")


def report(summary):
    lines = ["# Локальные кандидаты норм в пуле · dev v19", "",
             "129 кейсов, 164 gold-нормы. Top-5 статей, m700, запросы, dense/BM25, "
             "представители цитат, score и упаковщик неизменны. Во всех вариантах "
             "размер пула одинаков в каждом кейсе; лимит 3000 оценочных токенов. "
             "Исходный пул, порядок и контекст воспроизведены покейсово по v15. "
             "Holdout не использован.", "",
             "После глобальных 40 кандидатов local3/local5 предлагают до 10 новых "
             "цитат из первых 3/5 норм каждой статьи. Неиспользованные места "
             "заполняются исходными overlap-кандидатами. underrep начинает со "
             "статей, реже представленных в глобальных 40. Контроль depth берёт "
             "кандидатов той же численности по исходному score.", "",
             "| Метод | Мест | Пул /164 | Контекст hier / strict | Все нормы /129 | Покрытие текста | Recall@10 | +/− в пуле | +/− в контексте |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        for slots in (20, 30):
            s = summary[f"{method}_{slots}"]
            lines.append(f"| {method} | {slots} | {s['pool_found']} | "
                         f"{s['found']} / {s['strict_found']} | {s['all_cases']} | "
                         f"{s['coverage']:.4f} | {s['ranking']['10']['recall']:.4f} | "
                         f"+{len(s['pool_gains'])}/−{len(s['pool_losses'])} | "
                         f"+{len(s['gains'])}/−{len(s['losses'])} |")
    lines += ["", "Локальные предложения вернули в пул три пропуска ст. 7 ч. 3 "
              "(три кейса, три группы жалоб), но при прежнем score ни одна из этих "
              "норм не вошла в контекст 20/3000 или 30/3000. Другие 22 пропуска "
              "пула остались. Простое расширение depth при 30 местах потеряло "
              "четыре попадания ст. 42 ч. 2 п. 4, входящие в четыре кейса. "
              "Следовательно, подтверждён разрыв между локальным и глобальным "
              "предложением кандидатов, но не улучшение конечного retrieval.", "",
              "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_local_pool_v19",
              "```", "", "Полные обмены и хеши входов: data/analysis/norm_local_pool_v19/.", ""]
    (ROOT / "evals/reports/norm_local_pool_v19.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
