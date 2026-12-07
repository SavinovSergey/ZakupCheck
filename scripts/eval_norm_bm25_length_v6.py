"""Isolate BM25 length correction before RRF, with the selected v5 baseline.

Fixed raw-BM25 representative windows; no dense calls, gold-based selection,
article changes or edits to production retrieval.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import statistics

import numpy as np
from rank_bm25 import BM25Okapi

from scripts import eval_norm_budget_v5 as b5
from scripts.eval_article_length_penalty_dev import denominator
from index.dense import cache_paths

e = b5.e
BASELINE = e.inputs.ROOT / "evals/baselines/exact_norm_dev_v5_soft_length.json"
OUT = e.inputs.ANALYSIS / "norm_bm25_length_v6"
REPORT = e.inputs.ROOT / "evals/reports/norm_bm25_length_v6.md"
CONFIGS = {
    "raw": (0.75, "none", 1., 0.),
    "b1": (1., "none", 1., 0.),
    "power025": (0.75, "power", 1., 0.25),
    "power05": (0.75, "power", 1., 0.5),
    "log05": (0.75, "log", 1., 0.5),
    "log05_threshold2": (0.75, "log", 2., 0.5),
    "article_setting": (1., "log", 2., 0.5),
}
PROTOCOL = {"lexical_configs": CONFIGS, "final_cost_powers": [0., 0.25],
            "lexical_length": "BM25 tokenizer token count; mean across all 2102 chunks",
            "local_representatives": "fixed from unmodified BM25 b=0.75",
            "candidate_pool": 40, "articles": 5, "rrf_k": 30,
            "max_chunks": 20, "budget": 3000,
            "study": "fixed exploratory dev grid; no holdout"}


def penalize(scores, lengths, average, kind, threshold, strength):
    scores = np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError("division penalty requires finite nonnegative BM25 scores")
    divisors = np.array([denominator(n, average, threshold, kind, strength) for n in lengths])
    return scores / divisors


def rank_and_pack(indices, representatives, dense, lexical, costs, final_power):
    dense_order = e.norm.ranked_indices(dense, indices)
    lexical_order = e.norm.ranked_indices(lexical, indices)
    utility = defaultdict(float)
    for ranking in (dense_order, lexical_order):
        for rank, i in enumerate(ranking, 1):
            utility[i] += 1 / (30 + rank)
    order = [i for i in sorted(utility, key=lambda i: (-utility[i], i)) if i in representatives]
    pool = order[:40]
    final = sorted(pool, key=lambda i: (-utility[i] / costs[i] ** final_power, i))
    return order, b5.greedy(final, costs), dense_order, lexical_order


def main():
    baseline = json.loads(BASELINE.read_text())
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    assert hashes == baseline["input_sha256"]
    assert e.norm.sha256(b5.OUT / "rows.jsonl") == baseline["source_rows_sha256"]
    assert e.norm.sha256(b5.OUT / "packs.jsonl") == baseline["source_packs_sha256"]
    v5_meta = json.loads((b5.OUT / "meta.json").read_text())
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    source_rows = {(r["case_id"], r["gold_norm_id"]): r
                   for r in e.norm.read_jsonl(b5.OUT / "rows.jsonl")
                   if r["method"] == baseline["source_method"]}
    source_packs = {(r["case_id"], r["method"]): r
                    for r in e.norm.read_jsonl(b5.OUT / "packs.jsonl")}
    docs = [e.tokenize(c.text) or ["_empty"] for c in chunks]
    lengths = [len(d) for d in docs]
    average = statistics.mean(lengths)
    indexes = {value: BM25Okapi(docs, k1=1.5, b=value, epsilon=0.25) for value in (0.75, 1.)}
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, c in enumerate(chunks):
        for article in {e.article_key(n) for n in c.norm_ids}:
            by_article[article].append(i)
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    primary = {cid for cid, c in cases.items()
               if e.norm.gold_cohort(e.norm.resolved_gold_units(c, units)) == "all_specific"}
    queries = {q["case_id"]: q for q in queries}
    assert len(primary) == 129
    rows, packs = [], []
    for number, cid in enumerate(sorted(primary), 1):
        path = e.DIR / f"case_{cid}.json"
        assert e.norm.sha256(path) == v4_meta["case_sha256"][path.name]
        views = json.loads(path.read_text())["query_views"]
        vectors = []
        for text in views["full"]:
            vp = e.DIR / "embeddings" / (e.digest([
                v4_meta["manifest"]["inputs"]["model"], 8192, e.DENSE_QUERY_PREFIX, text]) + ".npy")
            assert e.norm.sha256(vp) == v5_meta["query_vectors_sha256"][vp.name]
            vectors.append(np.load(vp, allow_pickle=False))
        dense = (raw @ e.normalize(np.stack(vectors)).T).max(axis=1)
        tokens = e.tokenize(queries[cid]["blind_query"])
        scores_by_b = {value: index.get_scores(tokens) for value, index in indexes.items()}
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        stages, _ = e.stage_rankings(chunks, indices, articles, by_article, scores_by_b[0.75], dense)
        representatives = set(stages["bm25", "rrf"])
        variants = {}
        for config, (value, kind, threshold, strength) in CONFIGS.items():
            lexical = penalize(scores_by_b[value], lengths, average, kind, threshold, strength)
            for power in PROTOCOL["final_cost_powers"]:
                method = "baseline" if config == "raw" and power == 0.25 else f"{config}_final{power:g}"
                variants[method] = rank_and_pack(indices, representatives, dense, lexical, costs, power)
        # All retrieval decisions have been made without gold.
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for method, (order, selected, dense_order, lexical_order) in variants.items():
            pool = order[:40]
            assert len(selected) == len(set(selected)) <= 20 and set(selected) <= set(pool)
            assert sum(costs[i] for i in selected) <= 3000
            if method in {"baseline", "raw_final0"}:
                source_method = baseline["source_method"] if method == "baseline" else "backfill_pool40"
                ref = source_packs[cid, source_method]
                assert [chunks[i].chunk_id for i in pool] == ref["pool"]
                assert [chunks[i].chunk_id for i in selected] == ref["selected"]
            packed = [chunks[i] for i in selected]
            packs.append({"case_id": cid, "method": method,
                          "pool": [chunks[i].chunk_id for i in pool],
                          "selected": [chunks[i].chunk_id for i in selected],
                          "tokens": sum(costs[i] for i in selected)})
            def position(gold, ranking):
                return next((rank for rank, i in enumerate(ranking, 1)
                             if e.norm.is_match(gold, chunks[i], units)), None)
            for gold in golds:
                hit = any(e.norm.is_match(gold, c, units) for c in packed)
                strict = any(gold.norm_id in c.norm_ids for c in packed)
                coverage = e.norm.covered_fraction(packed, (gold.char_start, gold.char_end))
                rank = position(gold, order)
                pool_hit = rank is not None and rank <= 40
                article = e.article_key(gold.norm_id)
                if article not in articles:
                    loss = "article_top5_miss"
                elif hit:
                    loss = "found"
                elif not pool_hit:
                    loss = "candidate_pool_miss"
                else:
                    loss = "budget_selection_miss"
                if method == "baseline":
                    ref = source_rows[cid, gold.norm_id]
                    assert (hit, strict, coverage, loss, pool_hit) == (
                        ref["budget_hit"], ref["strict_budget_hit"], ref["span_coverage_budget"],
                        ref["first_loss"], ref["pool_hit"])
                rows.append({"case_id": cid, "case_group_id": cases[cid]["case_group_id"],
                             "method": method, "gold_norm_id": gold.norm_id,
                             "budget_hit": hit, "strict_budget_hit": strict,
                             "span_coverage_budget": coverage, "pool_hit": pool_hit,
                             "first_loss": loss, "rrf_representative_rank": rank,
                             "bm25_rank": position(gold, lexical_order),
                             "dense_rank": position(gold, dense_order),
                             "matches": [{"id": c.chunk_id, "text": c.text} for c in packed
                                         if e.norm.is_match(gold, c, units)]})
        if number % 30 == 0:
            print(f"evaluated {number}/129", flush=True)
    OUT.mkdir(exist_ok=True)
    for name, data in (("rows", rows), ("packs", packs)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    summary = summarize(rows, packs)
    assert all(summary["baseline"][key] == baseline["expected"][key]
               for key in ("norms", "cases", "strict", "coverage", "pool_hits"))
    metadata = {"protocol": PROTOCOL, "baseline_sha256": e.norm.sha256(BASELINE), "inputs": hashes,
                "v5_meta_sha256": e.norm.sha256(b5.OUT / "meta.json"),
                "script_sha256": e.norm.sha256(Path(__file__)),
                "article_penalty_script_sha256": e.norm.sha256(e.inputs.ROOT / "scripts/eval_article_length_penalty_dev.py"),
                "lengths": {"mean": average, "min": min(lengths), "max": max(lengths),
                            "above_mean": sum(n > average for n in lengths),
                            "above_double_mean": sum(n > 2 * average for n in lengths)},
                "rows_sha256": e.norm.sha256(OUT / "rows.jsonl"),
                "packs_sha256": e.norm.sha256(OUT / "packs.jsonl"), "summary": summary}
    (OUT / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    report(rows, metadata)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def comparison(rows, reference, method):
    selected = defaultdict(list)
    for r in rows:
        if r["method"] in {reference, method}:
            selected[r["case_id"], r["method"]].append(r)
    ids = sorted({cid for cid, _ in selected})
    ci = e.paired_group_bootstrap(
        [statistics.mean(r["budget_hit"] for r in selected[cid, reference]) for cid in ids],
        [statistics.mean(r["budget_hit"] for r in selected[cid, method]) for cid in ids],
        [selected[cid, method][0]["case_group_id"] for cid in ids], samples=2000)
    return {"delta": ci.mean_delta, "ci": [ci.low, ci.high]}


def summarize(rows, packs):
    base = {(r["case_id"], r["gold_norm_id"]): r for r in rows if r["method"] == "baseline"}
    assert len(base) == 164 and sum(r["budget_hit"] for r in base.values()) == 95
    summary = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == method]
        pp = [p for p in packs if p["method"] == method]
        by_case = defaultdict(list)
        for r in rr:
            by_case[r["case_id"]].append(r)
        assert len(rr) == 164 and len(pp) == len(by_case) == 129
        summary[method] = {
            "norms": sum(r["budget_hit"] for r in rr),
            "cases": sum(all(r["budget_hit"] for r in group) for group in by_case.values()),
            "strict": sum(r["strict_budget_hit"] for r in rr),
            "coverage": statistics.mean(r["span_coverage_budget"] for r in rr),
            "pool_hits": sum(r["pool_hit"] for r in rr),
            "gains": sum(r["budget_hit"] and not base[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in rr),
            "losses": sum(not r["budget_hit"] and base[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in rr),
            "median_chunks": statistics.median(len(p["selected"]) for p in pp),
            "median_tokens": statistics.median(p["tokens"] for p in pp),
            "loss_reasons": dict(Counter(r["first_loss"] for r in rr)),
            **comparison(rows, "baseline", method),
        }
    return summary


def report(rows, metadata):
    lines = ["# Штраф за длину BM25 до RRF · dev v6", "",
             "Новая зафиксированная база: v5 length_0.25_pool40 — 95/164 нормы, 65/129 полностью покрытых кейсов. "
             "Конфигурация и хеши: `evals/baselines/exact_norm_dev_v5_soft_length.json`. "
             "Top-5 статей, полный запрос с окном dense 8192, m700, 20 чанков / 3000 оценочных токенов неизменны. "
             "Выбор окон каждой нормы фиксирован по исходному BM25 b=0.75. Меняется только глобальный BM25 "
             "перед RRF и наличие финального штрафа. Генератор, holdout и рабочий pipeline не затронуты.", "",
             "## Формулы и параметры", "",
             "`r = max(1, BM25_token_count / (threshold × corpus_mean_length))`. "
             "Power: `BM25 / r^strength`; log: `BM25 / (1 + strength × ln(r))`. "
             "Короткие чанки не получают дополнительного бонуса; нулевой score остаётся нулевым. "
             "Отрицательные и нечисловые score запрещены. Средняя длина считается по полному корпусу, не по кейсу.", "",
             "Для BM25 длина — число лексических токенов; для финального отбора стоимость — ceil(chars/3). "
             "`final0.25`: RRF_score / cost^0.25; `final0`: исходный порядок RRF. "
             "В обоих случаях пул — top-40 нового RRF и последовательная упаковка до 20/3000. "
             "k1=1.5, epsilon=0.25, RRF k=30, равные веса dense/BM25.", "",
             "| Конфигурация | b | Вид | Порог средней длины | Сила |", "|---|---:|---|---:|---:|"]
    for label, (value, kind, threshold, strength) in CONFIGS.items():
        lines.append(f"| {label} | {value} | {kind} | {threshold:g} | {strength:g} |")
    length = metadata["lengths"]
    lines += ["", f"Длина m700: средняя {length['mean']:.2f}, диапазон {length['min']}–{length['max']} "
              f"лексических токенов. Выше средней — {length['above_mean']}/2102 чанка, "
              f"выше двойной средней — только {length['above_double_mean']}/2102. "
              "article_setting воспроизводит использованную на статьях настройку b=1/log/threshold=2/strength=0.5.", "",
              "## Результаты относительно новой базы", "",
              "| Метод | Нормы в пуле | Нормы /164 | Все нормы /129 | Строгий ID | Покрытие | + / − | Δ Recall кейса, 95% ДИ |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for method, s in metadata["summary"].items():
        lines.append(f"| {method} | {s['pool_hits']} | {s['norms']} | {s['cases']} | {s['strict']} | "
                     f"{s['coverage']:.3f} | +{s['gains']}/−{s['losses']} | "
                     f"{s['delta']:+.3f} [{s['ci'][0]:+.3f}; {s['ci'][1]:+.3f}] |")
    lines += ["", "## Вклад штрафа BM25 при одинаковом финальном отборе", "",
              "| Конфигурация | Без финального штрафа: Δ Recall кейса, 95% ДИ | С final0.25: Δ Recall кейса, 95% ДИ |",
              "|---|---|---|"]
    for config in CONFIGS:
        if config == "raw":
            continue
        controls = [comparison(rows, ref, f"{config}_final{power}")
                    for ref, power in (("raw_final0", "0"), ("baseline", "0.25"))]
        lines.append(f"| {config} | " + " | ".join(
            f"{s['delta']:+.3f} [{s['ci'][0]:+.3f}; {s['ci'][1]:+.3f}]" for s in controls) + " |")
    best = metadata["summary"]["b1_final0.25"]
    lines += ["", "## Вывод", "",
              f"Сохранённая база остаётся 95/164. Лучший результат этой сетки — b=1 с прежним "
              f"финальным штрафом 0.25: {best['norms']}/164 нормы, {best['cases']}/129 полностью "
              f"покрытых кейсов, {best['strict']} строгих ID, покрытие {best['coverage']:.3f}. "
              f"Парные изменения: +{best['gains']}/−{best['losses']}. ДИ прироста Recall кейса "
              f"[{best['ci'][0]:+.3f}; {best['ci'][1]:+.3f}] включает ноль; преимущество пока неустойчиво.", "",
              "Явные степенные и логарифмические штрафы при b=0.75 не превысили новую базу. "
              "Настройка со статей article_setting даёт тот же результат, что b=1 без дополнительного "
              "штрафа; при final0.25 совпадают все выбранные чанки покейсово. Порог 2×средней "
              "затрагивает лишь пять m700-чанков. Поэтому наблюдаемый прирост относится к b=1, "
              "а отдельный положительный вклад внешнего логарифмического штрафа не установлен.", "",
              "У b1_final0.25 возвращены два вхождения п. 1 ч. 2 ст. 42 (из-за попадания в пул), "
              "одно п. 1 ч. 1 ст. 31 и одно ч. 6 ст. 31 (из-за изменения отбора из пула). "
              "Потеряны одно вхождение п. 12 ч. 1 ст. 42 и одно ч. 4 ст. 31; оба остаются в пуле, "
              "но вытесняются при финальном отборе. Ранг нормы может улучшиться, а попадание в "
              "бюджет ухудшиться из-за одновременного изменения конкурирующих кандидатов.", "",
              "Удалять финальный штраф не следует по этому эксперименту: даже b=1 даёт лишь 89/164 "
              "без него. Изменение BM25 перед RRF и экономный финальный отбор решают разные части задачи. "
              "Новая база 95/164 не заменена автоматически; b=1 сохранён как дополнительный кандидат."]
    base = {(r["case_id"], r["gold_norm_id"]): r for r in rows if r["method"] == "baseline"}
    changes = defaultdict(lambda: [0, 0])
    for r in rows:
        old = base[r["case_id"], r["gold_norm_id"]]["budget_hit"]
        if old != r["budget_hit"]:
            changes[r["method"], r["gold_norm_id"]][0 if r["budget_hit"] else 1] += 1
    lines += ["", "## Изменившиеся попадания", "", "| Метод | Норма | Вернулось | Потерялось |", "|---|---|---:|---:|"]
    for (method, nid), (g, l) in sorted(changes.items()):
        lines.append(f"| {method} | {nid.split(':art.')[1]} | {g} | {l} |")
    lines += ["", "## Воспроизведение", "",
              "Пулы и выбранные чанки baseline покейсово совпадают с v5; совпадают иерархические попадания, "
              "строгие ID, покрытие и причины потерь. Контроль без финального штрафа совпадает с v5 backfill_pool40. "
              "Входные хеши и кеши эмбеддингов проверены. Все 14 вариантов соблюдают 20/3000. "
              "Парный bootstrap по группам case_group_id, 2000 повторов; без поправки на множественные сравнения. "
              "Это исследовательское сравнение на многократно использованном dev.", "",
              "```bash", "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_bm25_length_v6",
              ".venv/bin/python -m pytest -q tests/test_norm_bm25_length_v6.py", "```", "",
              "Подробные ранги BM25, dense и RRF, выбранные цитаты, пулы и результаты: "
              "`data/analysis/norm_bm25_length_v6/` (gitignored). Версии входов и кода в `meta.json`.", "",
              f"SHA rows: `{metadata['rows_sha256']}`.",
              f"SHA packs: `{metadata['packs_sha256']}`.", ""]
    REPORT.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
