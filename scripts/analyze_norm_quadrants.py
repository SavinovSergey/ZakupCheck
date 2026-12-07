"""Reproducible case/chunk confusion analysis of saved exact-norm retrieval.

Input contract: JSONL packs with case_id, method, pool, selected (chunk IDs).
Supports the current frozen dev cohort/corpus; arbitrary selection methods can
use trace_only. Features prefixed ref_ always describe the unchanged raw search.
Gold-negative means unconfirmed by annotations, not adjudicated irrelevant.
"""
import argparse
from array import array
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import statistics

import numpy as np

from scripts import eval_norm_candidate_pools_v7 as v7
from index.dense import cache_paths

e = v7.e
QUADRANTS = ("TP", "FP", "FN", "TN")
INTRINSIC = ("chars", "lexical_tokens", "budget_cost", "own_span_coverage_min",
             "own_unit_chars_max", "windows_per_norm_max", "n_norm_ids", "position_in_own_unit")
NUMERIC = INTRINSIC + (
    "ref_bm25_score", "ref_dense_score", "ref_best_fragment_dense", "ref_fragment_dense_lift",
    "ref_bm25_rank", "ref_dense_rank", "ref_rrf_rank", "ref_rank_disagreement",
    "ref_local_bm25_rank", "ref_local_dense_rank", "ref_local_rrf_rank", "article_rank",
    "argument_token_overlap", "claim_token_overlap", "argument_tokens", "claim_tokens",
    "fragment_count", "article_chunk_count", "same_article_selected", "same_article_pool",
    "actual_cost_adjusted_score", "actual_selection_rank", "tokens_remaining_before",
    "slots_remaining_before")
CATEGORICAL = ("article", "level", "chunking", "length_bin", "explicit_reference",
               "covers_any_whole_unit", "covers_all_own_units", "article_mentioned_in_query",
               "selection_outcome")
REFERENCE = re.compile(r"\b(?:стать(?:я|и|е|ю|ей|ёй)|част(?:ь|и|ью)|пункт(?:а|е|ом)?)\s+\d", re.I)


def quadrant(relevant, selected):
    return ("TP" if selected else "FN") if relevant else ("FP" if selected else "TN")


def cliff_delta(left, right):
    """P(left > right) - P(left < right), including ties as zero."""
    if not len(left) or not len(right):
        return None
    right = np.sort(np.asarray(right, dtype=float))
    less = np.searchsorted(right, left, side="left").sum()
    greater = (len(right) - np.searchsorted(right, left, side="right")).sum()
    return float((less - greater) / (len(left) * len(right)))


class FeatureStats:
    def __init__(self):
        self.numeric = {q: {name: array("d") for name in NUMERIC} for q in QUADRANTS}
        self.categories = {q: {name: Counter() for name in CATEGORICAL} for q in QUADRANTS}
        self.by_case = defaultdict(lambda: defaultdict(lambda: [0., 0]))
        self.counts = Counter()

    def add(self, q, case_id, features):
        self.counts[q] += 1
        for name in NUMERIC:
            value = features.get(name)
            if value is not None:
                assert math.isfinite(value), name
                self.numeric[q][name].append(float(value))
                acc = self.by_case[q, name][case_id]
                acc[0] += value
                acc[1] += 1
        for name in CATEGORICAL:
            self.categories[q][name][str(features[name])] += 1

    def summary(self):
        result = {"counts": dict(self.counts), "numeric": {}, "categories": self.categories,
                  "effects": {}}
        for name in NUMERIC:
            result["numeric"][name] = {}
            for q in QUADRANTS:
                values = np.asarray(self.numeric[q][name])
                means = [s / n for s, n in self.by_case[q, name].values()]
                result["numeric"][name][q] = ({"n": len(values), "mean": float(values.mean()),
                    "p10": float(np.quantile(values, .1)), "q1": float(np.quantile(values, .25)),
                    "median": float(np.median(values)), "q3": float(np.quantile(values, .75)),
                    "p90": float(np.quantile(values, .9)), "min": float(values.min()),
                    "max": float(values.max()), "case_balanced_mean": statistics.mean(means),
                    "cases": len(means)} if len(values) else {"n": 0})
            result["effects"][name] = {
                "TP_vs_FN": cliff_delta(self.numeric["TP"][name], self.numeric["FN"][name]),
                "TP_vs_FP": cliff_delta(self.numeric["TP"][name], self.numeric["FP"][name])}
        return result


def replay_selection(pool, scores, costs, budget=3000, slots=20):
    """Verify the declared selector and expose both active budget constraints."""
    order = sorted(pool, key=lambda i: (-scores[i] / costs[i] ** .25, i))
    selected, decisions = [], {}
    for rank, i in enumerate(order, 1):
        outcome = "chunk_limit" if len(selected) >= slots else "token_budget" if costs[i] > budget else "selected"
        decisions[i] = {"actual_selection_rank": rank, "tokens_remaining_before": budget,
                        "slots_remaining_before": slots - len(selected), "selection_outcome": outcome,
                        "actual_cost_adjusted_score": scores[i] / costs[i] ** .25}
        if outcome == "selected":
            selected.append(i)
            budget -= costs[i]
    return selected, decisions


def validate_packs(records, case_ids, chunk_by_id):
    by_case = {}
    for row in records:
        cid = row["case_id"]
        if cid in by_case:
            raise ValueError(f"duplicate case: {cid}")
        for field in ("pool", "selected"):
            values = row[field]
            if len(values) != len(set(values)) or not set(values) <= set(chunk_by_id):
                raise ValueError(f"invalid {field} IDs: {cid}")
        if not set(row["selected"]) <= set(row["pool"]) or len(row["selected"]) > 20:
            raise ValueError(f"selected outside pool or over chunk limit: {cid}")
        by_case[cid] = row
    if set(by_case) != case_ids:
        raise ValueError("pack case IDs must exactly match all-specific dev cohort")
    return by_case


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packs", type=Path, default=v7.v6.b5.OUT / "packs.jsonl")
    p.add_argument("--method", default="length_0.25_pool40")
    p.add_argument("--selection-rule", choices=("raw_rrf", "b1_rrf", "norm_rrf", "trace_only"), default="raw_rrf")
    p.add_argument("--representatives", choices=("raw_bm25", "unknown"), default="raw_bm25")
    p.add_argument("--article-cutoff", type=int, choices=(5, 10), default=5)
    p.add_argument("--out", type=Path, default=e.inputs.ANALYSIS / "norm_quadrants_v5")
    p.add_argument("--report", type=Path, default=e.inputs.ROOT / "evals/reports/norm_quadrants_v5.md")
    p.add_argument("--report-only", action="store_true", help="verify saved artifacts and rebuild Markdown without feature extraction")
    return p.parse_args()


def run(args):
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    primary = {cid for cid, c in cases.items()
               if e.norm.gold_cohort(e.norm.resolved_gold_units(c, units)) == "all_specific"}
    source_meta_path = args.packs.parent / "meta.json"
    source_meta = json.loads(source_meta_path.read_text())
    source_inputs = source_meta.get("inputs", source_meta.get("manifest", {}).get("inputs", {}))
    if any(source_inputs.get(k) != v for k, v in hashes.items()):
        raise ValueError("source pack metadata does not match frozen corpus/queries/article rankings")
    trace_hashes = source_meta.get("trace_sha256", {})
    expected_pack_hash = source_meta.get("packs_sha256") or (trace_hashes.get("packs") if isinstance(trace_hashes, dict) else None)
    if expected_pack_hash != e.norm.sha256(args.packs):
        raise ValueError("pack hash missing or mismatched in sibling meta.json")
    chunk_by_id = {c.chunk_id: i for i, c in enumerate(chunks)}
    records = [r for r in e.norm.read_jsonl(args.packs) if r["method"] == args.method]
    packs = validate_packs(records, primary, chunk_by_id)
    queries = {q["case_id"]: q for q in queries}
    v4_meta = json.loads((e.DIR / "results.meta.json").read_text())
    v5_meta = json.loads((v7.v6.b5.OUT / "meta.json").read_text())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    bm25_b1 = e.BM25Okapi([e.tokenize(c.text) or ["_empty"] for c in chunks], b=1.)
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    token_sets = [set(e.tokenize(c.text)) for c in chunks]
    by_article, by_norm = defaultdict(list), defaultdict(list)
    for i, c in enumerate(chunks):
        for a in {e.article_key(n) for n in c.norm_ids}:
            by_article[a].append(i)
        for n in c.norm_ids:
            by_norm[n].append(i)
    static = []
    for i, c in enumerate(chunks):
        own = [units[n] for n in c.norm_ids]
        cover = [e.norm.covered_fraction([c], (u.char_start, u.char_end)) for u in own]
        nt = len(e.tokenize(c.text))
        articles = {e.article_key(n) for n in c.norm_ids}
        if len(articles) != 1:
            raise ValueError("this feature extractor requires chunks within one article")
        a = next(iter(articles))
        static.append({"chars": len(c.text), "lexical_tokens": nt, "budget_cost": costs[i],
            "own_span_coverage_min": min(cover), "own_unit_chars_max": max(len(u.text) for u in own),
            "windows_per_norm_max": max(len(by_norm[n]) for n in c.norm_ids), "n_norm_ids": len(c.norm_ids),
            "position_in_own_unit": max(0., (c.char_start - own[0].char_start) / max(1, own[0].char_end - own[0].char_start)),
            "article": a, "level": "+".join(sorted({u.level for u in own})), "chunking": c.chunking,
            "length_bin": "<=25" if nt <= 25 else "26-50" if nt <= 50 else "51-75" if nt <= 75 else ">75",
            "explicit_reference": bool(REFERENCE.search(c.text)), "covers_any_whole_unit": max(cover) >= 1-1e-12,
            "covers_all_own_units": min(cover) >= 1-1e-12, "article_chunk_count": len(by_article[a])})
    confusion = defaultdict(Counter)
    stats = {f"{scope}/{stage}": FeatureStats() for scope in ("corpus", "articles", "representatives") for stage in ("pool", "final")}
    stats["representatives/final_strict"] = FeatureStats()
    stats["representatives/final_without_frequent_gold_cases"] = FeatureStats()
    stats["representatives/final_uncovered_gold"] = FeatureStats()
    frequency = Counter(g.norm_id for cid in primary for g in e.norm.resolved_gold_units(cases[cid], units))
    most_frequent = sorted(frequency, key=lambda n: (-frequency[n], n))[0]
    redundant_fn = defaultdict(Counter)
    length_conditioned = {name: FeatureStats() for name in ("<=25", "26-50", "51-75", ">75")}
    norm_rows, case_rows, vector_hashes = [], [], {}
    norm_cases = defaultdict(lambda: {q: set() for q in QUADRANTS})
    samples = {q: [] for q in QUADRANTS}
    boundary = {q: [] for q in QUADRANTS}
    args.out.mkdir(parents=True, exist_ok=True)
    pair_path = args.out / "case_chunks.jsonl.gz"
    with pair_path.open("wb") as raw_file, gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0, compresslevel=1) as output:
        for number, cid in enumerate(sorted(primary), 1):
            source_case = e.DIR / f"case_{cid}.json"
            assert e.norm.sha256(source_case) == v4_meta["case_sha256"][source_case.name]
            views = json.loads(source_case.read_text())["query_views"]
            vectors = []
            for text in views["full"] + views["fragments"]:
                vp = e.DIR / "embeddings" / (e.digest([v4_meta["manifest"]["inputs"]["model"], 8192, e.DENSE_QUERY_PREFIX, text]) + ".npy")
                vector_hashes[vp.name] = e.norm.sha256(vp)
                vectors.append(np.load(vp, allow_pickle=False))
            ds = raw @ e.normalize(np.stack(vectors)).T
            dense = ds[:, :len(views["full"])].max(axis=1)
            best_fragment = ds[:, len(views["full"]):].max(axis=1)
            query = queries[cid]["blind_query"]
            _, claim = query.split(e.norm.QUERY_SEPARATOR)
            argument = views["argument"]
            arg_set, claim_set = set(e.tokenize(argument)), set(e.tokenize(claim))
            argument_tokens, claim_tokens = len(e.tokenize(argument)), len(e.tokenize(claim))
            mentioned_articles = {"art." + number for number in re.findall(
                r"стать(?:я|и|е|ю|ей|ёй)\s+(\d+(?:\.\d+)*)", query, re.I)}
            lexical = bm25.get_scores(e.tokenize(query))
            articles = article_rankings[cid][:args.article_cutoff]
            indices = sorted({i for a in articles for i in by_article[a]})
            eligible = set(indices)
            reps = v7.representatives(chunks, indices, lexical, articles)
            rep_set = set(reps.values())
            channels = [e.norm.ranked_indices(values, indices) for values in (dense, lexical)]
            ref_scores = v7.rrf_scores(channels)
            ref_order = v7.ranked(ref_scores)
            ref_ranks = [{i: r for r, i in enumerate(order, 1)} for order in (channels[0], channels[1], ref_order)]
            local = [{}, {}, {}]
            for a, ii in by_article.items():
                orders = [e.norm.ranked_indices(values, ii) for values in (dense, lexical)]
                orders.append(v7.ranked(v7.rrf_scores(orders)))
                for target, order in zip(local, orders):
                    target.update({i: r for r, i in enumerate(order, 1)})
            pool = [chunk_by_id[i] for i in packs[cid]["pool"]]
            selected = [chunk_by_id[i] for i in packs[cid]["selected"]]
            assert set(pool) <= eligible and sum(costs[i] for i in selected) <= 3000
            if args.representatives == "raw_bm25" and not set(pool) <= rep_set:
                raise ValueError("pool contains non-BM25 representative; use --representatives unknown")
            scores = ref_scores
            if args.selection_rule == "b1_rrf":
                scores = v7.rrf_scores([channels[0], e.norm.ranked_indices(bm25_b1.get_scores(e.tokenize(query)), indices)])
            elif args.selection_rule == "norm_rrf":
                scores, _ = v7.norm_scores(chunks, indices, dense, lexical, reps)
            decisions = {}
            if args.selection_rule != "trace_only":
                replay, decisions = replay_selection(pool, scores, costs)
                if replay != selected:
                    raise ValueError(f"declared selector does not reproduce {cid}; choose correct rule or trace_only")
            pool_set, selected_set = set(pool), set(selected)
            golds = e.norm.resolved_gold_units(cases[cid], units)
            matched = {g.norm_id: {i for i, c in enumerate(chunks) if e.norm.is_match(g, c, units)} for g in golds}
            positive = set().union(*matched.values())
            strict_positive = {i for i, c in enumerate(chunks) if any(g.norm_id in c.norm_ids for g in golds)}
            gold_found = {g.norm_id for g in golds if matched[g.norm_id] & selected_set}
            selected_articles = Counter(static[i]["article"] for i in selected)
            pool_articles = Counter(static[i]["article"] for i in pool)
            for g in golds:
                mm = matched[g.norm_id]
                hit = g.norm_id in gold_found
                reason = ("found" if hit else "no_structural_chunk" if not mm else "article_miss" if not mm & eligible
                          else "representative_miss" if args.representatives == "raw_bm25" and not mm & rep_set
                          else "pool_miss" if not mm & pool_set else "selection_miss")
                norm_rows.append({"case_id": cid, "case_group_id": cases[cid]["case_group_id"], "norm_id": g.norm_id,
                    "matching_chunks": len(mm), "matching_in_articles": len(mm & eligible),
                    "matching_in_representatives": len(mm & rep_set), "pool_hit": bool(mm & pool_set),
                    "hit": hit, "strict_hit": any(g.norm_id in chunks[i].norm_ids for i in selected),
                    "coverage": e.norm.covered_fraction([chunks[i] for i in selected], (g.char_start, g.char_end)),
                    "first_loss": reason})
            case_rows.append({"case_id": cid, "case_group_id": cases[cid]["case_group_id"],
                "norms": len(golds), "found": len(gold_found), "all_found": len(gold_found) == len(golds),
                "pool_size": len(pool), "selected_chunks": len(selected), "tokens": sum(costs[i] for i in selected)})
            for i, c in enumerate(chunks):
                relevant, strict = i in positive, i in strict_positive
                qp, qf = quadrant(relevant, i in pool_set), quadrant(relevant, i in selected_set)
                scopes = ["corpus"] + (["articles"] if i in eligible else []) + (["representatives"] if i in rep_set else [])
                for scope in scopes:
                    for label, y in (("hierarchy", relevant), ("strict", strict)):
                        confusion[f"{scope}/pool/{label}"][quadrant(y, i in pool_set)] += 1
                        confusion[f"{scope}/final/{label}"][quadrant(y, i in selected_set)] += 1
                f = dict(static[i])
                a = f["article"]
                dr, br = ref_ranks[0].get(i), ref_ranks[1].get(i)
                f.update({"ref_bm25_score": float(lexical[i]), "ref_dense_score": float(dense[i]),
                    "ref_best_fragment_dense": float(best_fragment[i]), "ref_fragment_dense_lift": float(best_fragment[i]-dense[i]),
                    "ref_dense_rank": dr, "ref_bm25_rank": br, "ref_rrf_rank": ref_ranks[2].get(i),
                    "ref_rank_disagreement": abs(dr-br) if dr is not None else None,
                    "ref_local_dense_rank": local[0][i], "ref_local_bm25_rank": local[1][i], "ref_local_rrf_rank": local[2][i],
                    "article_rank": article_rankings[cid].index(a)+1 if a in article_rankings[cid] else None,
                    "argument_token_overlap": len(token_sets[i] & arg_set)/max(1, len(token_sets[i])),
                    "claim_token_overlap": len(token_sets[i] & claim_set)/max(1, len(token_sets[i])),
                    "argument_tokens": argument_tokens, "claim_tokens": claim_tokens,
                    "fragment_count": len(views["fragments"]), "same_article_selected": selected_articles[a],
                    "same_article_pool": pool_articles[a],
                    "article_mentioned_in_query": a in mentioned_articles,
                    "selection_outcome": "selected" if i in selected_set else "outside_articles" if i not in eligible
                        else "not_representative" if args.representatives == "raw_bm25" and i not in rep_set
                        else "outside_pool" if i not in pool_set else "not_selected_trace_only"})
                f.update(decisions.get(i, {}))
                for scope in ("corpus", "articles", "representatives"):
                    if scope in scopes:
                        stats[scope + "/pool"].add(qp, cid, f)
                        stats[scope + "/final"].add(qf, cid, f)
                mg = sorted(g.norm_id for g in golds if i in matched[g.norm_id])
                all_found_elsewhere = bool(mg) and set(mg) <= gold_found and i not in selected_set
                if qf == "FN":
                    for scope in scopes:
                        redundant_fn[scope]["total_FN"] += 1
                        redundant_fn[scope]["all_gold_IDs_found_elsewhere"] += int(all_found_elsewhere)
                        redundant_fn[scope]["some_gold_ID_found_elsewhere"] += int(bool(set(mg) & gold_found))
                row = {"case_id": cid, "case_group_id": cases[cid]["case_group_id"], "chunk_id": c.chunk_id,
                    "norm_ids": c.norm_ids, "y_gold_hierarchy": relevant, "y_gold_strict": strict,
                    "in_articles": i in eligible, "ref_is_representative": i in rep_set,
                    "in_pool": i in pool_set, "in_context": i in selected_set,
                    "quadrant_pool": qp, "quadrant_final": qf, "matched_gold_ids": mg,
                    "gold_norm_already_found_elsewhere": bool(set(mg) & gold_found) and i not in selected_set,
                    "all_matched_gold_found_elsewhere": all_found_elsewhere,
                    "features": f}
                output.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                if i in rep_set:
                    stats["representatives/final_strict"].add(quadrant(strict, i in selected_set), cid, f)
                    if not (qf == "FN" and all_found_elsewhere):
                        stats["representatives/final_uncovered_gold"].add(qf, cid, f)
                    if most_frequent not in {g.norm_id for g in golds}:
                        stats["representatives/final_without_frequent_gold_cases"].add(qf, cid, f)
                    length_conditioned[f["length_bin"]].add(qf, cid, f)
                    for nid in c.norm_ids:
                        norm_cases[nid][qf].add(cid)
                    example = {**row, "text": c.text}
                    key = hashlib.sha256((cid + c.chunk_id).encode()).hexdigest()
                    samples[qf].append((key, example))
                    samples[qf] = sorted(samples[qf], key=lambda x: x[0])[:3]
                    boundary[qf].append((-(ref_scores[i]/costs[i]**.25), cid, c.chunk_id, example))
                    boundary[qf] = sorted(boundary[qf], key=lambda x: x[:3])[:3]
            if number % 20 == 0:
                print(f"analyzed {number}/129", flush=True)
    summary = {"confusion": {k: {q: counts[q] for q in QUADRANTS} for k, counts in confusion.items()},
        "features": {name: collector.summary() for name, collector in stats.items()},
        "length_conditioned": {name: collector.summary() for name, collector in length_conditioned.items()},
        "redundant_FN": dict(redundant_fn),
        "sensitivity_excluded_gold": {"norm_id": most_frequent, "cases": frequency[most_frequent]},
        "norm_metrics": {"occurrences": len(norm_rows), "found": sum(r["hit"] for r in norm_rows),
            "pool_found": sum(r["pool_hit"] for r in norm_rows), "strict_found": sum(r["strict_hit"] for r in norm_rows),
            "coverage": statistics.mean(r["coverage"] for r in norm_rows),
            "all_cases": sum(r["all_found"] for r in case_rows),
            "losses": dict(Counter(r["first_loss"] for r in norm_rows))},
        "own_norm_case_counts": {nid: {q: len(ids) for q, ids in counts.items()} for nid, counts in norm_cases.items()}}
    expected = source_meta.get("summary", {}).get(args.method, {})
    for old, new in (("norms", "found"), ("cases", "all_cases"), ("all_cases", "all_cases"), ("strict", "strict_found"), ("coverage", "coverage")):
        if old in expected:
            assert expected[old] == summary["norm_metrics"][new], old
    examples = {q: {"deterministic_sample": [r for _, r in samples[q]],
                     "high_reference_score": [r for *_, r in boundary[q]]} for q in QUADRANTS}
    for name, value in (("summary", summary), ("examples", examples)):
        (args.out / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    for name, values in (("norms", norm_rows), ("cases", case_rows)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in values))
    manifest = {"method": args.method, "selection_rule": args.selection_rule, "representatives": args.representatives,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "article_cutoff": args.article_cutoff, "source_packs": str(args.packs.resolve()), "inputs": hashes,
        "source_meta_sha256": e.norm.sha256(source_meta_path), "source_packs_sha256": e.norm.sha256(args.packs),
        "query_vectors_sha256": vector_hashes, "raw_vectors_sha256": e.norm.sha256(raw_path),
        "code_sha256": {str(p.relative_to(e.inputs.ROOT)): e.norm.sha256(p) for p in
                        (Path(__file__), Path(v7.__file__), Path(e.norm.__file__))},
        "artifacts": {p.name: e.norm.sha256(p) for p in sorted(args.out.iterdir())
                      if p.name in {"summary.json", "examples.json", "norms.jsonl", "cases.jsonl", "case_chunks.jsonl.gz"}}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_report(args.report, summary, norm_rows, manifest)
    print(json.dumps(summary["norm_metrics"], ensure_ascii=False, indent=2))


def write_report(path, summary, norm_rows, manifest):
    m = summary["norm_metrics"]
    lines = ["# Четыре квадранта поиска норм", "",
        f"Метод: `{manifest['method']}`. 129 all-specific dev-кейсов, 2102 чанка корпуса на кейс; "
        f"{m['found']}/{m['occurrences']} gold-норм, {m['all_cases']}/129 полностью покрытых кейсов. "
        f"Строгий ID: {m['strict_found']}; среднее покрытие gold-текста: {m['coverage']:.3f}.", "",
        "## Определения и ограничения", "",
        "Единица матрицы — пара кейс–чанк. y=1: совпадение с gold-нормой; prediction=1: чанк "
        "в сохранённом пуле или в итоговом контексте. TP/FP/FN/TN определяются независимо для двух этапов. "
        "Иерархическая разметка допускает дочерний пункт для gold-части; строгая требует точного norm_id. "
        "FP — выбранный чанк без подтверждения в gold, а не доказанная юридическая нерелевантность.", "",
        "corpus — все 2102 чанка; articles — чанки выбранных статей; representatives — фиксированные "
        "BM25-представители norm_id (референсный поднабор). Не выбранное окно уже найденной нормы "
        "тоже является FN по чанкам. Поэтому отдельно считаются norm-level попадания и причины потери. "
        "Большое число TN в полном корпусе делает общую accuracy малоинформативной; её не используем.", "",
        "Префикс ref_ означает исходный BM25 b=.75 / dense / chunk-RRF, даже при анализе другого метода. "
        f"Фактический селектор: `{manifest['selection_rule']}`; он покейсово воспроизводится, кроме trace_only. "
        "При trace_only причины отказа по токенам/слотам не выдумываются. "
        "Ранг статьи доступен только в сохранённом top-10; null вне него не заменяется нулём.", "",
        "Численные признаки сравниваются как распределения, не как доказательства причинности. "
        "Cliff δ = P(TP>x другой группы) − P(TP<x другой группы), ties=0. Повторные кейсы/нормы "
        "зависимы: p-value не считаются. В JSON также есть mean с равным весом кейсов и статистика "
        "по уникальным norm_id. Голд-совпадения и результаты упаковки являются диагностическими "
        "полями, не допустимыми признаками обучаемого ранжировщика.", "",
        "## Матрицы", "", "| Область / этап / разметка | TP | FP* | FN | TN |", "|---|---:|---:|---:|---:|"]
    primary = summary["features"]["representatives/final"]
    clean = summary["features"]["representatives/final_uncovered_gold"]
    def median(feature, q, data=primary):
        value = data["numeric"][feature][q]
        return "—" if not value["n"] else f"{value['median']:.3g}"
    redundancy = summary["redundant_FN"]["representatives"]
    top_fp = sorted(summary["own_norm_case_counts"].items(), key=lambda x: (-x[1]["FP"], x[0]))[:3]
    findings = ["## Основные наблюдения", "",
        f"- Среди референсных представителей {redundancy['total_FN']} FN-чанков, но для "
        f"{redundancy['all_gold_IDs_found_elsewhere']} все связанные gold-ID уже найдены другим чанком. "
        "Для исследования реальных пропусков добавлен срез final_uncovered_gold, исключающий эти FN.",
        "- Медианная длина в лексических токенах: "
        f"TP={median('lexical_tokens', 'TP')}, FP*={median('lexical_tokens', 'FP')}, "
        f"FN={median('lexical_tokens', 'FN')}; FN после исключения уже найденных норм="
        f"{median('lexical_tokens', 'FN', clean)}. Сравнение длин зависит от этапа выбора окна и метки.",
        "- Медианный глобальный dense-ранг: "
        f"TP={median('ref_dense_rank', 'TP')}, FP*={median('ref_dense_rank', 'FP')}, "
        f"непокрытые FN={median('ref_dense_rank', 'FN', clean)}; локальный dense-ранг непокрытых FN="
        f"{median('ref_local_dense_rank', 'FN', clean)}. Это наблюдение о текущем scorer, не причинный эффект.",
        "- Доля уникальных слов чанка, встречающихся в доводе: "
        f"медиана TP={median('argument_token_overlap', 'TP')}, FP*={median('argument_token_overlap', 'FP')}, "
        f"непокрытые FN={median('argument_token_overlap', 'FN', clean)}. "
        "Ниже приведены проверки внутри диапазонов длины, на строгих ID и без самой частой gold-нормы.",
        "- Часто выбранные собственные norm_id без gold-подтверждения: " + "; ".join(
            f"{nid.split(':art.')[1]} — {counts['FP']} кейсов" for nid, counts in top_fp) +
        ". Это кандидаты на ручную проверку полноты gold и избыточности контекста; автоматическое исключение не обосновано.",
        "- Сходство с claim, явные отсылки, структурный уровень, полнота собственной нормы и "
        "число окон сравниваются в подробных таблицах. Источники и критерии не меняют retrieval.", ""]
    pos = lines.index("## Определения и ограничения")
    lines[pos:pos] = findings
    for name, counts in summary["confusion"].items():
        lines.append(f"| {name} | " + " | ".join(str(counts[q]) for q in QUADRANTS) + " |")
    lines += ["", "## FN-окна уже найденных норм", "",
              "Считается совпадение ID/иерархии, а не полнота цитаты. Даже если все связанные gold-ID "
              "найдены другим чанком, дополнительное окно может быть полезно для покрытия текста.", "",
              "| Область | Всего FN-окон | Все связанные gold-нормы уже найдены |", "|---|---:|---:|"]
    for scope, counts in summary["redundant_FN"].items():
        lines.append(f"| {scope} | {counts['total_FN']} | {counts['all_gold_IDs_found_elsewhere']} |")
    for scope in ("corpus", "articles", "representatives"):
        for stage in ("pool", "final"):
            st = summary["features"][scope+"/"+stage]
            lines += ["", f"## Признаки: {scope}, {stage}", "",
                "Медиана [Q1; Q3]; пропуски исключаются отдельно по признаку. Полные n, p10/p90, "
                "min/max и средние с равным весом кейсов сохранены в summary.json.", "",
                "| Признак | TP | FP* | FN | TN | δ TP–FN | δ TP–FP |", "|---|---|---|---|---|---:|---:|"]
            for feature in NUMERIC:
                def cell(q):
                    s = st["numeric"][feature][q]
                    return "—" if not s["n"] else f"{s['median']:.3g} [{s['q1']:.3g}; {s['q3']:.3g}]"
                effect = st["effects"][feature]
                lines.append(f"| {feature} | " + " | ".join(cell(q) for q in QUADRANTS) + " | " +
                    " | ".join("—" if effect[k] is None else f"{effect[k]:+.3f}" for k in ("TP_vs_FN", "TP_vs_FP")) + " |")
    st = summary["features"]["representatives/final"]
    lines += ["", "## Проверки устойчивости описательных различий", "",
              "1. Строгие ID вместо иерархической метки. 2. Исключены все кейсы с самой частой gold-нормой: "
              f"`{summary['sensitivity_excluded_gold']['norm_id']}` "
              f"({summary['sensitivity_excluded_gold']['cases']} кейса). "
              "3. final_uncovered_gold исключает только FN-чанки, все связанные gold-ID которых уже "
              "найдены другим выбранным чанком. Это диагностические срезы, без настройки retrieval по ним.", "",
              "| Срез | Признак | δ TP–FN | δ TP–FP |", "|---|---|---:|---:|"]
    selected_features = ("lexical_tokens", "windows_per_norm_max", "ref_local_dense_rank",
                         "ref_fragment_dense_lift", "argument_token_overlap", "claim_token_overlap")
    for name in ("representatives/final", "representatives/final_strict", "representatives/final_without_frequent_gold_cases", "representatives/final_uncovered_gold"):
        for feature in selected_features:
            eff = summary["features"][name]["effects"][feature]
            lines.append(f"| {name} | {feature} | " + " | ".join(
                "—" if eff[k] is None else f"{eff[k]:+.3f}" for k in ("TP_vs_FN", "TP_vs_FP")) + " |")
    lines += ["", "Сравнение TP и FP внутри диапазонов длины (доля слов чанка, встречающихся в доводе):", "",
              "| Длина | Число TP / FP | Медиана overlap TP / FP | δ TP–FP |", "|---|---|---|---:|"]
    for name, data in summary["length_conditioned"].items():
        values = data["numeric"]["argument_token_overlap"]
        tp, fp = values["TP"], values["FP"]
        delta = data["effects"]["argument_token_overlap"]["TP_vs_FP"]
        if tp["n"] and fp["n"]:
            lines.append(f"| {name} | {tp['n']} / {fp['n']} | {tp['median']:.3f} / {fp['median']:.3f} | {delta:+.3f} |")
    lines += ["", "## Структура и длина: representatives/final", "",
              "Для категории показаны числа пар, не независимых кейсов. FP* не подтверждены gold.", "",
              "| Признак / значение | TP | FP* | FN | TN | Доля выбранных среди gold-положительных |",
              "|---|---:|---:|---:|---:|---:|"]
    for feature in ("level", "chunking", "length_bin", "explicit_reference", "covers_all_own_units", "selection_outcome"):
        values = sorted({value for q in QUADRANTS for value in st["categories"][q][feature]})
        for value in values:
            counts = {q: st["categories"][q][feature].get(value, 0) for q in QUADRANTS}
            rate = counts["TP"] / (counts["TP"]+counts["FN"]) if counts["TP"]+counts["FN"] else None
            lines.append(f"| {feature} / {value} | " + " | ".join(str(counts[q]) for q in QUADRANTS) +
                         (f" | {rate:.3f} |" if rate is not None else " | — |"))
    lines += ["", "## Gold-нормы без умножения на число окон", "",
              f"Первые причины потери: `{json.dumps(m['losses'], ensure_ascii=False)}`.", "",
              "| Норма | Кейсов | Найдена | Все окна: медиана | Покрытие текста: среднее |", "|---|---:|---:|---:|---:|"]
    by_norm = defaultdict(list)
    for r in norm_rows:
        by_norm[r["norm_id"]].append(r)
    for nid, rr in sorted(by_norm.items(), key=lambda pair: (-sum(not r["hit"] for r in pair[1]), pair[0])):
        lines.append(f"| {nid.split(':art.')[1]} | {len(rr)} | {sum(r['hit'] for r in rr)} | "
                     f"{statistics.median(r['matching_chunks'] for r in rr)} | {statistics.mean(r['coverage'] for r in rr):.3f} |")
    lines += ["", "## Часто выбранные нормы без подтверждения gold", "",
              "Уникальные case_id на собственный norm_id чанка; несколько окон в одном кейсе считаются один раз. "
              "Один ID может встречаться в нескольких квадрантах в одном кейсе через разные окна.", "",
              "| Норма | Кейсов FP* | Кейсов TP | Кейсов FN |", "|---|---:|---:|---:|"]
    for nid, counts in sorted(summary["own_norm_case_counts"].items(), key=lambda x: (-x[1]["FP"], x[0]))[:20]:
        lines.append(f"| {nid.split(':art.')[1]} | {counts['FP']} | {counts['TP']} | {counts['FN']} |")
    lines += ["", "## Артефакты и воспроизведение", "",
              "`case_chunks.jsonl.gz`: все пары и признаки; `summary.json`: распределения и эффекты; "
              "`norms.jsonl`: по кейсу/gold-норме; `cases.jsonl`: по кейсу; `examples.json`: "
              "по три детерминированных примера каждого квадранта и три примера с высоким "
              "референсным score, с исходным текстом закона. Примеры не являются ручной переоценкой релевантности.", "",
              "```bash", "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.analyze_norm_quadrants " +
              " ".join("--"+k.replace("_", "-")+" "+shlex.quote(str(v)) for k, v in manifest["arguments"].items() if k != "report_only"), "```", "",
              "Другой метод задаётся --packs, --method, --selection-rule и отдельными --out/--report. "
              "Для неизвестного селектора: --selection-rule trace_only; если меняется выбор окон — "
              "--representatives unknown. Скрипт требует sibling meta.json с inputs и packs_sha256 "
              "либо trace_sha256.packs; проверяет ровно 129 ID, корпус/запросы/статьи, отсутствие дублей "
              "и лимиты. Произвольные новые корпуса/сплиты требуют отдельного адаптера входов.", "",
              f"SHA pair trace: `{manifest['artifacts']['case_chunks.jsonl.gz']}`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def report_only(args):
    manifest = json.loads((args.out / "manifest.json").read_text())
    for name, digest in manifest["artifacts"].items():
        if e.norm.sha256(args.out / name) != digest:
            raise ValueError(f"artifact changed: {name}")
    for name, digest in manifest["code_sha256"].items():
        if e.norm.sha256(e.inputs.ROOT / name) != digest:
            raise ValueError(f"analysis code changed: {name}; rerun extraction")
    _, _, _, _, _, hashes = e.inputs.load_inputs()
    if hashes != manifest["inputs"]:
        raise ValueError("corpus/query/article inputs changed")
    write_report(args.report, json.loads((args.out / "summary.json").read_text()),
                 list(e.norm.read_jsonl(args.out / "norms.jsonl")), manifest)
    print("VERIFIED_REPORT_REPLAY_OK")


if __name__ == "__main__":
    args = parse_args()
    report_only(args) if args.report_only else run(args)
