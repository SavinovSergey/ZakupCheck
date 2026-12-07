"""Fixed dev ablations: query fragments, structural views, dense reserve, tail articles.

No gold enters query construction, representations, or selection. Persist embeddings
by model/text hash and checkpoint per case. Quotes and diagnostic budgets stay m700.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics
import time

import numpy as np
from rank_bm25 import BM25Okapi

from scripts import eval_exact_norm_current_v3 as inputs
from scripts import eval_exact_norm_funnel as norm
from scripts.eval_norm_dense_bm25_stages_dev import stage_rankings
from scripts.run_frozen_article_rrf import dense_query_windows
from index.bm25 import Bm25Index, tokenize
from index.dense import DenseIndex, SentenceTransformerEncoder, normalize
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key

DIR = inputs.ANALYSIS / "norm_search_ablation_v4"
REPORT = inputs.ROOT / "evals/reports/norm_search_ablation_v4.md"
MODEL = inputs.ANALYSIS / "models/bge-m3-russian-legal"
PROTOCOL = {
    "version": 1, "query_max_tokens": 8192, "fragment_tokens": 384,
    "fragment_overlap": 48, "rrf_k": 30, "protected_head": 10,
    "dense_reserve": 3, "dense_reserve_pool": 10, "tail_reserve": 2,
    "tail_local_top": 3, "budget_chunks": 20, "budget_tokens": 3000,
    "baseline": "raw full query, BM25 representative per norm, global chunk RRF",
    "query_fusion": "equal full, claim, best fragment reciprocal ranks on representatives",
    "context_fusion": "equal raw and contextual representative RRF ranks",
    "tail_score": "sum reciprocal article, local RRF and global RRF ranks",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def model_fingerprint():
    files = sorted(p for p in MODEL.rglob("*") if p.is_file()
                   and p.suffix in {".json", ".safetensors", ".bin", ".model", ".txt"})
    return digest([(str(p.relative_to(MODEL)), norm.sha256(p)) for p in files])


def fragment_spans(text, tokenizer, max_tokens=384, overlap=48):
    """Cover every source character, preferring paragraph/sentence boundaries."""
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)["offset_mapping"]
    if not offsets:
        return [(0, len(text))] if text.strip() else []
    boundaries = {m.end() for m in re.finditer(r"\n+|[.!?;]\s+", text)}
    start = 0
    result = []
    while start < len(offsets):
        end = min(start + max_tokens - 32, len(offsets))
        if end < len(offsets):
            candidates = [i for i in range(start + (end - start) // 2, end)
                          if any(offsets[i - 1][1] <= b <= offsets[i][0] for b in boundaries)]
            if candidates:
                end = candidates[-1]
        left = 0 if start == 0 else offsets[start][0]
        right = len(text) if end == len(offsets) else offsets[end][0]
        result.append((left, right))
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)
    assert result[0][0] == 0 and result[-1][1] == len(text)
    assert all(a[1] >= b[0] for a, b in zip(result, result[1:]))
    return result


def query_views(query, tokenizer):
    argument, claim = query.split(norm.QUERY_SEPARATOR)
    argument = argument.removeprefix("Довод участника: ")
    spans = fragment_spans(argument, tokenizer)
    claim_spans = fragment_spans(claim, tokenizer, max_tokens=1024)
    return {
        "full": dense_query_windows(query, tokenizer),
        "claim": ["Оспариваемое условие: " + claim[a:b] for a, b in claim_spans],
        "fragments": ["Довод участника: " + argument[a:b] for a, b in spans],
        "spans": spans, "argument": argument,
    }


def lead(text, limit=450):
    first = re.split(r"\n\s*\d+(?:\.\d+)*\)", text, maxsplit=1)[0].strip()
    if len(first) <= limit:
        return first
    return first[:limit].rsplit(" ", 1)[0]


def structural_text(chunk, units):
    unit = units[chunk.norm_ids[0]]
    root = units[f"44FZ:{unit.edition_id}:art.{unit.article}"]
    parts = ["Статья: " + (root.title or lead(root.text))]
    parent = units.get(unit.parent_norm_id)
    if parent is not None and parent.level != "article":
        parts.append("Контекст родителя: " + lead(parent.text))
    if chunk.chunking == "window":
        parts.append("Начало нормы: " + lead(unit.text, 240))
    parts.append("Текст нормы: " + chunk.text)
    # Explicit corpus links only; do not infer article references from dev gold.
    refs = re.findall(r"в соответствии со стать[её]й\s+(\d+(?:\.\d+)?)", unit.text, re.I)
    for article in sorted(set(refs))[:1]:
        linked = units.get(f"44FZ:{unit.edition_id}:art.{article}")
        if linked is not None and not linked.is_repealed:
            parts.append("Явная отсылка: " + (linked.title or lead(linked.text)))
            children = sorted((u for u in units.values() if u.parent_norm_id == linked.norm_id
                               and not u.is_repealed), key=lambda u: u.order)
            if children:
                parts.append("Правило по отсылке: " + lead(children[0].text, 450))
    return "\n".join(parts)


class Embeddings:
    def __init__(self, encoder, model_hash):
        self.encoder = encoder
        self.model_hash = model_hash
        self.root = DIR / "embeddings"
        self.root.mkdir(parents=True, exist_ok=True)

    def encode(self, texts, prefix, label, batch=16):
        paths = [self.root / (digest([self.model_hash, 8192, prefix, text]) + ".npy") for text in texts]
        missing = list(dict.fromkeys(i for i, p in enumerate(paths) if not p.exists()))
        for start in range(0, len(missing), batch):
            ids = missing[start:start + batch]
            for i in ids:
                n = len(self.encoder.model.tokenizer(prefix + texts[i], truncation=False,
                                                    verbose=False)["input_ids"])
                if n > 8192:
                    raise ValueError(f"embedding would truncate {label}: {n}")
            vectors = self.encoder.encode([texts[i] for i in ids], prefix=prefix)
            for i, v in zip(ids, vectors, strict=True):
                np.save(paths[i], v)
            print(f"embed {label}: {min(start + batch, len(missing))}/{len(missing)} new", flush=True)
        return normalize(np.stack([np.load(p, allow_pickle=False) for p in paths]))


def merge(orders):
    scores = defaultdict(float)
    for order in orders:
        for rank, i in enumerate(order, 1):
            scores[i] += 1 / (30 + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def family_merge(full, claims, fragments):
    scores = {i: 1 / (30 + r) for r, i in enumerate(full, 1)}
    for family in (claims, fragments):
        best = defaultdict(float)
        for order in family:
            for rank, i in enumerate(order, 1):
                best[i] = max(best[i], 1 / (30 + rank))
        for i in scores:
            scores[i] += best[i]
    return sorted(scores, key=lambda i: (-scores[i], i))


def insert_reserve(order, candidates, limit, protected=10):
    head = order[:protected]
    selected = list(dict.fromkeys(i for i in candidates if i not in head))[:limit]
    result = head + selected + [i for i in order[protected:] if i not in selected]
    assert len(result) == len(set(result))
    return result, selected


def tail_candidates(articles, chunks, by_article, lexical, dense, global_order):
    global_ranks = {i: rank for rank, i in enumerate(global_order, 1)}
    candidates = []
    for article_rank, article in enumerate(articles[5:10], 6):
        indices = by_article.get(article, [])
        if not indices:
            continue
        orders, _ = stage_rankings(chunks, indices, [article], by_article, lexical, dense)
        for local_rank, i in enumerate(orders["bm25", "rrf"][:3], 1):
            score = sum(1 / (30 + r) for r in (article_rank, local_rank, global_ranks[i]))
            candidates.append((-score, i, article))
    chosen, used = [], set()
    for _, i, article in sorted(candidates):
        if article not in used:
            chosen.append(i)
            used.add(article)
    return chosen


def method_name(q, c, r, t):
    return "_".join(x for x, flag in zip(("fragments", "context", "dense_reserve", "tail"), (q, c, r, t)) if flag) or "baseline"


def run():
    queries, cases, article_rankings, chunks, units, hashes = inputs.load_inputs()
    primary = {case_id: case for case_id, case in cases.items()
               if norm.gold_cohort(norm.resolved_gold_units(case, units)) == "all_specific"}
    queries = [q for q in queries if q["case_id"] in primary]
    assert len(queries) == 129
    old_path = inputs.ANALYSIS / "norm_dense_bm25_stages_dev.jsonl"
    old_meta = json.loads((inputs.ANALYSIS / "norm_dense_bm25_stages_dev.meta.json").read_text())
    if old_meta["trace_sha256"] != norm.sha256(old_path):
        raise ValueError("reference trace fingerprint changed")
    old = {(r["case_id"], r["gold_norm_id"], r["article_count"]): r
           for r in norm.read_jsonl(old_path) if r["local_method"] == "bm25" and r["global_method"] == "rrf"}
    hashes["baseline_trace"] = norm.sha256(old_path)
    hashes["model"] = model_fingerprint()
    hashes["script"] = norm.sha256(Path(__file__))
    manifest = {"protocol": PROTOCOL, "inputs": hashes}
    DIR.mkdir(exist_ok=True)
    manifest_path = DIR / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("experiment inputs/code changed; use a new experiment directory")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    encoder = SentenceTransformerEncoder(str(MODEL), query_prefix=DENSE_QUERY_PREFIX,
                                         document_prefix="", max_tokens=512)
    raw_dense = DenseIndex.load_cached(chunks, encoder, cache_dir=inputs.CACHE,
                                       model_name=DENSE_MODEL, max_chunk=700)
    if raw_dense is None or raw_dense.truncated:
        raise ValueError("verified m700 cache required")
    hashes_cache = DIR / "raw_cache_sha256.json"
    raw_cache = {p.name: norm.sha256(p) for p in inputs.CACHE.glob("*") if p.is_file()}
    if hashes_cache.exists() and json.loads(hashes_cache.read_text()) != raw_cache:
        raise ValueError("raw embedding cache changed")
    hashes_cache.write_text(json.dumps(raw_cache, indent=2) + "\n")
    encoder.max_tokens = encoder.model.max_seq_length = 8192
    embeddings = Embeddings(encoder, hashes["model"])
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for article in {article_key(nid) for nid in chunk.norm_ids}:
            by_article[article].append(i)
    bm25 = Bm25Index(chunks)
    contexts = [structural_text(c, units) for c in chunks]
    (DIR / "representations.jsonl").write_text("".join(json.dumps({"chunk_id": c.chunk_id, "text": t}, ensure_ascii=False) + "\n" for c, t in zip(chunks, contexts)))
    ctx_bm25 = BM25Okapi([tokenize(t) for t in contexts])
    context_vectors = embeddings.encode(contexts, "", "structural documents")
    started = time.monotonic()
    for number, query in enumerate(queries, 1):
        case_id = query["case_id"]
        path = DIR / f"case_{case_id}.json"
        if path.exists():
            print(f"cached case {number}/{len(queries)}", flush=True)
            continue
        views = query_views(query["blind_query"], encoder.model.tokenizer)
        texts = views["full"] + views["claim"] + views["fragments"]
        nf, nc = len(views["full"]), len(views["claim"])
        vf = embeddings.encode(views["full"], DENSE_QUERY_PREFIX, f"{number} full", batch=1)
        vs = embeddings.encode(texts[nf:], DENSE_QUERY_PREFIX, f"{number} fragments")
        vectors = np.concatenate((vf, vs))
        scores = {}
        for name, corpus_vectors, lexical_index in (("raw", raw_dense._vectors, bm25._bm25),
                                                     ("context", context_vectors, ctx_bm25)):
            ds = corpus_vectors @ vectors.T
            # Full query lexical scores use all text, matching the reference run.
            ls = np.stack([lexical_index.get_scores(tokenize(t)) for t in [query["blind_query"], *texts[nf:]]], axis=1)
            ds = np.column_stack((ds[:, :nf].max(axis=1), ds[:, nf:]))
            scores[name] = (ls, ds)
        lexical, dense = scores["raw"][0][:, 0], scores["raw"][1][:, 0]
        articles = article_rankings[case_id]
        orders_by_count, pools = {}, {}
        for count in (5, 10):
            indices = sorted({i for a in articles[:count] for i in by_article.get(a, [])})
            stages, _ = stage_rankings(chunks, indices, articles[:count], by_article, lexical, dense)
            orders_by_count[count] = stages
            pools[count] = set(stages["bm25", "rrf"])
        base_order = orders_by_count[5]["bm25", "rrf"]
        dense_order = orders_by_count[5]["bm25", "dense"]
        # All feature routes keep the same raw-BM25 representative pool.
        view_orders = {}
        indices5 = sorted({i for a in articles[:5] for i in by_article.get(a, [])})
        for name, (ls, ds) in scores.items():
            ranks = []
            for col in range(ls.shape[1]):
                order = norm.fuse_indices(norm.ranked_indices(ds[:, col], indices5), norm.ranked_indices(ls[:, col], indices5))
                ranks.append([i for i in order if i in pools[5]])
            view_orders[name, False] = ranks[0]
            view_orders[name, True] = family_merge(ranks[0], ranks[1:1+nc], ranks[1+nc:])
        assert view_orders["raw", False] == base_order
        all10 = sorted({i for a in articles[:10] for i in by_article.get(a, [])})
        global10 = norm.fuse_indices(norm.ranked_indices(dense, all10), norm.ranked_indices(lexical, all10))
        tail = tail_candidates(articles, chunks, by_article, lexical, dense, global10)
        variants = {}
        insertions = {}
        for q, c, r, t in itertools.product((False, True), repeat=4):
            name = method_name(q, c, r, t)
            order = view_orders["raw", q]
            if c:
                order = merge([order, view_orders["context", q]])
            added_dense, added_tail = [], []
            if r:
                order, added_dense = insert_reserve(order, dense_order[:10], 3)
            if t:
                # Preserve the already inserted dense reserve as well as the head.
                order, added_tail = insert_reserve(order, tail, 2, protected=10 + len(added_dense))
            variants[name] = order
            insertions[name] = {"dense": added_dense, "tail": added_tail}
        variants["baseline_top10"] = orders_by_count[10]["bm25", "rrf"]
        rows, case_rows = [], []
        golds = norm.resolved_gold_units(primary[case_id], units)
        for name, order in variants.items():
            ranked = [chunks[i] for i in order]
            pack = norm.budget_pack(ranked)
            count = 10 if "tail" in name or name == "baseline_top10" else 5
            case_rows.append({"method": name, "top20": [c.chunk_id for c in ranked[:20]],
                              "packed": [c.chunk_id for c in pack], "packed_chars": sum(len(c.text) for c in pack),
                              "inserted": {k: [chunks[i].chunk_id for i in v] for k, v in insertions.get(name, {}).items()}})
            for gold in golds:
                article = article_key(gold.norm_id)
                arank = articles.index(article) + 1 if article in articles else None
                diag = norm.diagnose(gold, arank, [chunks[i] for i in by_article[article]], ranked, units, article_cutoff=count)
                if name in {"baseline", "baseline_top10"}:
                    ref = old[case_id, gold.norm_id, count]
                    if any(diag[k] != ref[k] for k in ("hierarchy_rank", "strict_id_rank", "budget_hit")):
                        raise ValueError(f"baseline replay mismatch: {case_id} {gold.norm_id} {name}")
                rows.append({"case_id": case_id, "case_group_id": primary[case_id]["case_group_id"],
                             "gold_norm_id": gold.norm_id, "gold_article": article, "method": name,
                             "strict_budget_hit": any(gold.norm_id in c.norm_ids for c in pack), **diag})
        payload = {"case_id": case_id, "query_views": views, "case_results": case_rows, "rows": rows}
        path.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
        print(f"evaluated {number}/129; fragments={len(views['fragments'])}; elapsed={time.monotonic()-started:.1f}s", flush=True)
    return summarize()


def summarize():
    manifest = json.loads((DIR / "manifest.json").read_text())
    if manifest["inputs"]["script"] != norm.sha256(Path(__file__)):
        raise ValueError("report script version differs from the measured protocol")
    _, cases, _, _, units, hashes = inputs.load_inputs()
    if any(manifest["inputs"][k] != v for k, v in hashes.items()):
        raise ValueError("current input hashes differ from experiment")
    primary = {i for i, c in cases.items() if norm.gold_cohort(norm.resolved_gold_units(c, units)) == "all_specific"}
    payloads = [json.loads(p.read_text()) for p in sorted(DIR.glob("case_*.json"))]
    if {r["case_id"] for r in payloads} != primary:
        raise ValueError("incomplete dev run")
    rows = [r for p in payloads for r in p["rows"]]
    methods = sorted({r["method"] for r in rows}, key=lambda m: (m != "baseline", m))
    baseline = {(r["case_id"], r["gold_norm_id"]): r for r in rows if r["method"] == "baseline"}
    assert len(baseline) == 164 and sum(r["budget_hit"] for r in baseline.values()) == 83
    summary = {}
    for method in methods:
        selected = [r for r in rows if r["method"] == method]
        by_case = defaultdict(list)
        for r in selected:
            by_case[r["case_id"]].append(r)
        assert len(selected) == 164 and len(by_case) == 129
        ids = sorted(by_case)
        b = [statistics.mean(baseline[i, r["gold_norm_id"]]["budget_hit"] for r in by_case[i]) for i in ids]
        c = [statistics.mean(r["budget_hit"] for r in by_case[i]) for i in ids]
        ci = paired_group_bootstrap(b, c, [by_case[i][0]["case_group_id"] for i in ids], samples=2000)
        summary[method] = {
            "norms": sum(r["budget_hit"] for r in selected),
            "all_cases": sum(all(r["budget_hit"] for r in rr) for rr in by_case.values()),
            "at20": sum(r["top_k_hit"]["20"] for r in selected),
            "strict": sum(r["strict_budget_hit"] for r in selected),
            "coverage": statistics.mean(r["span_coverage_budget"] for r in selected),
            "gain": sum(r["budget_hit"] and not baseline[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in selected),
            "loss": sum(not r["budget_hit"] and baseline[r["case_id"], r["gold_norm_id"]]["budget_hit"] for r in selected),
            "losses": dict(Counter(r["first_loss"] for r in selected)),
            "case_recall_delta": ci.mean_delta, "ci_lower": ci.low, "ci_upper": ci.high,
        }
    trace = DIR / "results.jsonl"
    trace.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    meta = {"manifest": manifest, "summary": summary, "trace_sha256": norm.sha256(trace),
            "case_sha256": {p.name: norm.sha256(p) for p in sorted(DIR.glob("case_*.json"))}}
    (DIR / "results.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Фрагменты довода, контекст нормы и резерв кандидатов · dev v4", "",
             "129 кейсов, 164 gold-вхождения; зафиксированный финальный рейтинг статей, "
             "исправленные координаты m700, окно dense 8192, бюджет 20 чанков / 3000 "
             "оценочных токенов (ceil(chars/3)). Holdout не использован. Все варианты "
             "посчитаны при заранее фиксированных параметрах; выбор по dev исследовательский.", "",
             "Baseline: top-5 статей, одно окно на norm_id по полному BM25 и общий RRF. "
             "Ранги и ID-попадания baseline top-5 и top-10 покейсово сверены с прежним trace. "
             "Строгий ID и покрытие посчитаны по исходным цитатам с исправленными координатами.", "",
             "| Метод | Нормы @20 | Нормы в бюджете | Все нормы кейса | Строгий ID | Покрытие | + / − | Δ Recall кейса, 95% ДИ |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for method, s in summary.items():
        lines.append(f"| {method} | {s['at20']} | {s['norms']}/164 | {s['all_cases']}/129 | {s['strict']} | "
                     f"{s['coverage']:.3f} | +{s['gain']}/−{s['loss']} | {s['case_recall_delta']:+.3f} [{s['ci_lower']:+.3f}; {s['ci_upper']:+.3f}] |")
    lines += ["", "Параметры фиксированы до оценки:", "",
              "- fragments: полный запрос + claim + покрывающие весь довод фрагменты до 384 токенов с перекрытием 48. "
              "RRF по трём семействам; фрагменты дают максимум reciprocal rank, а не сумму голосов.",
              "- context: отдельный поисковый текст — заголовок статьи, вводная фраза родителя, начало длинной нормы "
              "и явная ссылка с первым правилом. RRF исходного и контекстного представлений. Цитата не меняется.",
              "- dense_reserve: после первых 10 позиций до 3 отсутствующих кандидатов из dense top-10; затем основной рейтинг.",
              "- tail: до 2 норм из статей 6–10 после защищённой головы и dense-резерва; кандидаты из локального top-3, "
              "не больше одного на статью; сумма reciprocal rank статьи, локального и глобального RRF.",
              "- Все варианты сохраняют один и тот же пул окон, выбранных полным BM25 внутри статей. "
              "Новые признаки меняют ранжирование; лишь tail добавляет кандидатов из статей 6–10.", "",
              "## Частые нормы", "",
              "| Метод | 42 ч.2 п.1 /32 | 42 ч.2 п.4 /13 | 31 ч.6 /13 | 7 ч.3 /9 |", "|---|---:|---:|---:|---:|"]
    for method in methods:
        counts = [sum(r["budget_hit"] for r in rows if r["method"] == method and r["gold_norm_id"].endswith(s))
                  for s in (":art.42:ch.2:p.1", ":art.42:ch.2:p.4", ":art.31:ch.6", ":art.7:ch.3")]
        lines.append("| " + method + " | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "## Воспроизведение", "", "```bash",
              ".venv/bin/python -m scripts.eval_norm_search_ablation_v4",
              ".venv/bin/python -m scripts.eval_norm_search_ablation_v4 --report-only", "```", "",
              "Покейсовые trace, тексты представлений, полные запросы и их фрагменты находятся в gitignored "
              "`data/analysis/norm_search_ablation_v4/`. Кеш эмбеддингов привязан к тексту, префиксу, окну "
              "и SHA модели. Отчёт включает парный bootstrap по case_group_id (2000 повторов); "
              "интервалы не скорректированы на сравнение нескольких вариантов.", "",
              f"SHA результатов: `{meta['trace_sha256']}`.", ""]
    REPORT.write_text("\n".join(lines))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    summarize() if args.report_only else run()
