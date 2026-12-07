"""Dev ablations of input cleaning, query term frequency and grounded features.

Norm experiments keep article top5 and original BM25 quote representatives fixed.
Article experiments are separate, using the existing article selection rule.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
import statistics
import time

import numpy as np
from rank_bm25 import BM25Okapi

from scripts import query_features_v14 as qf
from scripts import eval_norm_lexical_overlap_v8 as v8
from scripts import eval_norm_ranking_metrics as metrics
from scripts import eval_norm_fragment_diversity_v10 as v10
from scripts.eval_article_dense_reserve_dev import top5_then_dense_tail
from scripts.eval_article_length_penalty_dev import denominator
from scripts.eval_article_verbatim_bm25_dev import build_variants
from scripts.run_frozen_article_rrf import build_representations, dense_query_windows
from scripts.validate_article_top5_selection_dev import bm25_restricted_selection
from index.article_cards import cards_fingerprint, rank_cards, article_rrf
from index.article_condition import article_metrics, source_fusion
from index.dense import cache_paths

e = v8.e
ROOT = e.inputs.ROOT
OUT = e.inputs.ANALYSIS / "query_features_v14"
REPORT = ROOT / "evals/reports/query_features_v14.md"
BASELINE = ROOT / "evals/baselines/exact_norm_dev_v8_idf_joint.json"
# Fixed before evaluation; no outcome-dependent thresholds or feature rules.
METHODS = {
    "baseline": ("raw", "raw", "full", False, False),
    "clean_bm25": ("clean", "raw", "full", False, False),
    "binary_bm25": ("raw", "binary", "full", False, False),
    "log_bm25": ("raw", "log", "full", False, False),
    "clean_log_bm25": ("clean", "log", "full", False, False),
    "clean_dense": ("raw", "raw", "clean", False, False),
    "clean_all": ("clean", "raw", "clean", False, False),
    "clean_all_log": ("clean", "log", "clean", False, False),
    "evidence_dense": ("raw", "raw", "full", True, False),
    "pair_fields": ("raw", "raw", "full", False, True),
    "combined": ("clean", "log", "clean", True, True),
}
PROTOCOL = dict(methods=METHODS, dense_window=8192, article_card_window=512,
                articles=5, pool="40 RRF + up to 10 IDF proposals", rrf_k=30,
                overlap_weight=.5, evidence_rrf_weight=.25, pair_score_bonus=.15,
                slots=20, tokens=3000, cost="ceil(chars/3)", cost_exponent=.25,
                secondary_slots=30,
                quote_representatives="fixed original-query BM25 b=.75",
                overlap_query="original argument, fixed in every ablation",
                features="complete evidence paragraphs + generic document/object/alleged defect labels",
                article_pair_fields="not applied: whole-article presence is too broad",
                split="137 dev articles, 129 all-specific dev norms; no holdout")


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def dump_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def add_evidence(scores, chunks, indices, reps, dense):
    maxima = {nid: max(float(dense[i]) for i in indices if nid in chunks[i].norm_ids)
              for nid in reps}
    positive = {}
    for rank, nid in enumerate(v8.v7.ranked(maxima), 1):
        i = reps[nid]
        positive[i] = max(positive.get(i, 0.), .25 / (30 + rank))
    return {i: value + positive.get(i, 0.) for i, value in scores.items()}


def make_pool(chunks, indices, dense, lexical, reps, argument, vocab, idf,
              feature=None, evidence=None, units=None):
    scores = v8.norm_fusion(chunks, indices, dense, lexical, reps)
    if evidence is not None:
        scores = add_evidence(scores, chunks, indices, reps, evidence)
    if feature is not None:
        bonuses = defaultdict(float)
        for nid, i in reps.items():
            bonuses[i] = max(bonuses[i], qf.compatibility(feature, units[nid].text))
        scores = {i: value * (1 + .15 * bonuses[i]) for i, value in scores.items()}
    base = v8.v7.ranked(scores)[:40]
    overlap = v8.overlap_scores(argument, reps, vocab, idf, True)
    qo = {i: 0. for i in scores}
    for nid, i in reps.items():
        qo[i] = max(qo[i], overlap[nid])
    return base + v10.proposals(base, qo), v8.add_overlap(scores, qo, .5)


def encode_inputs(queries, chunks, hashes, used):
    """Checkpoint independent query vectors; re-use only verified full-query cache."""
    from transformers import AutoTokenizer
    import torch
    torch.set_num_threads(8)
    model_hash = e.model_fingerprint()
    prior = json.loads((e.DIR / "results.meta.json").read_text())
    v5_meta = json.loads((v8.v7.v6.b5.OUT / "meta.json").read_text())
    assert model_hash == prior["manifest"]["inputs"]["model"]
    tokenizer = AutoTokenizer.from_pretrained(str(e.MODEL), local_files_only=True)
    encoder = None
    def get_encoder():
        nonlocal encoder
        if encoder is None:
            encoder = e.SentenceTransformerEncoder(str(e.MODEL), query_prefix=e.DENSE_QUERY_PREFIX,
                                                   document_prefix="", max_tokens=8192)
        return encoder
    embed_dir = OUT / "embeddings"
    embed_dir.mkdir(exist_ok=True)
    def encode(texts):
        paths = [embed_dir / (e.digest([model_hash, 8192, e.DENSE_QUERY_PREFIX, t]) + ".npy") for t in texts]
        for path, text in zip(paths, texts, strict=True):
            if not path.exists():
                assert len(tokenizer(e.DENSE_QUERY_PREFIX + text, truncation=False, verbose=False)["input_ids"]) <= 8192
                np.save(path, get_encoder().encode([text], prefix=e.DENSE_QUERY_PREFIX)[0])
            used.add(path)
        return e.normalize(np.stack([np.load(p, allow_pickle=False) for p in paths]))
    summaries = e.inputs.ANALYSIS / "article_summaries_deepseek.jsonl"
    frozen_dir = ROOT / "data/law/2026-08-04-frozen"
    cards = build_representations(frozen_dir, summaries)[2]
    used.update((summaries, frozen_dir / "norm_units.jsonl"))
    card_path = embed_dir / (e.digest([model_hash, 512, "", cards_fingerprint(cards)]) + ".npy")
    if not card_path.exists():
        enc = get_encoder()
        enc.model.max_seq_length = enc.max_tokens = 512
        np.save(card_path, enc.encode([c.text for c in cards], prefix=""))
        enc.model.max_seq_length = enc.max_tokens = 8192
    used.add(card_path)
    card_vectors = e.normalize(np.load(card_path, allow_pickle=False))
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == v5_meta["raw_vectors_sha256"]
    raw_vectors = e.normalize(np.load(raw_path, allow_pickle=False))
    used.update((raw_path, e.DIR / "results.meta.json", v8.v7.v6.b5.OUT / "meta.json"))
    result = {}
    traces = []
    for number, row in enumerate(queries, 1):
        cid = row["case_id"]
        view = qf.prepare(row["blind_query"])
        saved_path = e.DIR / f"case_{cid}.json"
        if saved_path.name in prior["case_sha256"]:
            assert e.norm.sha256(saved_path) == prior["case_sha256"][saved_path.name]
            used.add(saved_path)
            full = json.loads(saved_path.read_text())["query_views"]["full"]
            full_paths = [e.DIR / "embeddings" / (e.digest([model_hash, 8192, e.DENSE_QUERY_PREFIX, t]) + ".npy") for t in full]
            for p in full_paths:
                assert e.norm.sha256(p) == v5_meta["query_vectors_sha256"][p.name]
                used.add(p)
            full_vectors = e.normalize(np.stack([np.load(p, allow_pickle=False) for p in full_paths]))
        else:
            # Eight article-level cases were not part of the exact-norm cache.
            full = dense_query_windows(row["blind_query"], tokenizer)
            full_vectors = encode(full)
        vectors = {"full": full_vectors}
        lengths = {}
        started = time.monotonic()
        for label, text in (("clean", view["clean_query"]), ("evidence", view["features"]["text"])):
            if not text:
                vectors[label] = None
                lengths[label] = []
                continue
            query = text if label == "clean" else "Довод участника: " + text
            windows = dense_query_windows(query, tokenizer)
            lengths[label] = [len(tokenizer(e.DENSE_QUERY_PREFIX + t, truncation=False, verbose=False)["input_ids"]) for t in windows]
            vectors[label] = encode(windows)
        result[cid] = dict(view=view, dense={label: None if vv is None else (raw_vectors @ vv.T).max(axis=1)
                                           for label, vv in vectors.items()},
                           articles={label: None if vv is None else rank_cards(cards, (card_vectors @ vv.T).max(axis=1))
                                     for label, vv in vectors.items()})
        traces.append(dict(case_id=cid, **view, window_lengths=lengths))
        if number % 5 == 0:
            dump_rows(OUT / "input_views.jsonl", traces)
        print(f"encoded {number}/{len(queries)} {cid}, last={time.monotonic()-started:.1f}s", flush=True)
    dump_rows(OUT / "input_views.jsonl", traces)
    return result, model_hash


def main():
    OUT.mkdir(exist_ok=True)
    dump(OUT / "protocol.json", PROTOCOL)
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    frozen = json.loads(BASELINE.read_text())
    assert frozen["input_sha256"] == hashes
    assert e.norm.sha256(v8.OUT / "cases.jsonl") == frozen["source_cases_sha256"]
    old = {r["case_id"]: r for r in e.norm.read_jsonl(v8.OUT / "cases.jsonl") if r["method"] == "idf_joint_0.5"}
    used = {BASELINE, v8.OUT / "cases.jsonl", v8.OUT / "summary.json"}
    prior30_path = e.inputs.ANALYSIS / "norm_packing_v11/cases.jsonl"
    old30 = {r["case_id"]: r for r in e.norm.read_jsonl(prior30_path) if r["method"] == "slots30"}
    used.add(prior30_path)
    prepared, model_hash = encode_inputs(queries, chunks, hashes, used)
    lexical_index = e.Bm25Index(chunks)._bm25
    vocab, idf, _ = v8.build_lexicon(units)
    costs = {i: max(1, math.ceil(len(c.text)/3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, c in enumerate(chunks):
        for article in {e.article_key(n) for n in c.norm_ids}:
            by_article[article].append(i)
    rows, rows30 = [], []
    article_rows = []
    corpus = list(units.values())
    cards = build_variants(corpus)["full_articles"]
    docs = [e.tokenize(c.text) for c in cards]
    article_index = BM25Okapi(docs, k1=1.5, b=1., epsilon=.25)
    divisors = np.array([denominator(len(d), statistics.mean(map(len, docs)), 2., "log", .5) for d in docs])
    saved_fusion = json.loads(e.inputs.FUSION.read_text())
    saved_bm25 = json.loads(e.inputs.BM25_VIEWS.read_text())
    for num, query in enumerate(queries, 1):
        cid = query["case_id"]
        item = prepared[cid]
        view = item["view"]
        golds = e.norm.resolved_gold_units(cases[cid], units)
        primary = e.norm.gold_cohort(golds) == "all_specific"
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        full_lexical = lexical_index.get_scores(e.tokenize(query["blind_query"]))
        reps = v8.v7.representatives(chunks, indices, full_lexical, articles)
        norm_lex, article_lex = {}, {}
        for text_view, tf in sorted({(m[0], m[1]) for m in METHODS.values()}):
            text = query["blind_query"] if text_view == "raw" else view["clean_query"]
            norm_lex[text_view, tf] = qf.weighted_bm25(lexical_index, text, tf)
            article_lex[text_view, tf] = rank_cards(cards, qf.weighted_bm25(article_index, text, tf) / divisors)
        assert article_lex["raw", "raw"] == saved_bm25["rankings"][cid]["full_bm25"]
        assert item["articles"]["full"] == saved_fusion["cases"][cid]["dense"], cid
        for method, (text_view, tf, dense_view, use_evidence, use_pair) in METHODS.items():
            if primary:
                ev = item["dense"]["evidence"] if use_evidence else None
                pool, scores = make_pool(chunks, indices, item["dense"][dense_view], norm_lex[text_view, tf],
                                         reps, view["argument"], vocab, idf,
                                         view["features"] if use_pair else None, ev, units)
                order, selected = v8.order_and_pack(pool, scores, costs)
                assert len(selected) <= 20 and sum(costs[i] for i in selected) <= 3000
                selected_ids = [chunks[i].chunk_id for i in selected]
                pool_ids = [chunks[i].chunk_id for i in pool]
                if method == "baseline":
                    assert selected_ids == old[cid]["selected"] and pool_ids == old[cid]["pool"], cid
                rows.append(dict(case_id=cid, method=method, selected=selected_ids, pool=pool_ids,
                                 chunk_order=[chunks[i].chunk_id for i in order],
                                 norm_order=metrics.unique_norms(order, chunks),
                                 ranking=metrics.ranking_metrics(metrics.unique_norms(order, chunks), golds, units),
                                 context=metrics.context_metrics(selected, chunks, golds, units),
                                 found=[g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units) for i in selected)],
                                 pool_found=[g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units) for i in pool)],
                                 tokens=sum(costs[i] for i in selected)))
                selected30 = v8.v7.v6.b5.greedy(order, costs, slots=30)
                if method == "baseline":
                    assert [chunks[i].chunk_id for i in selected30] == old30[cid]["selected"]
                rows30.append(dict(rows[-1], selected=[chunks[i].chunk_id for i in selected30],
                                   context=metrics.context_metrics(selected30, chunks, golds, units),
                                   found=[g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units) for i in selected30)],
                                   tokens=sum(costs[i] for i in selected30)))
            # A broad whole-article field bonus would not isolate norm compatibility.
            if method == "pair_fields":
                continue
            dense = item["articles"][dense_view]
            if use_evidence and item["articles"]["evidence"] is not None:
                dense = article_rrf([dense, item["articles"]["evidence"]], weights=[1., .25], k=30, limit=84)
            lexical = article_lex[text_view, tf]
            rrf = source_fusion(dense, lexical)
            reserved = top5_then_dense_tail(rrf, dense)
            ranked = bm25_restricted_selection(reserved, dense, lexical, cutoff=3, margin=0)
            if method == "baseline":
                assert ranked[:10] == article_rankings[cid]
            article_rows.append(dict(case_id=cid, method=method, ranking=ranked,
                                     metrics={str(k): article_metrics(cases[cid]["target"]["gold_articles"], ranked, k)
                                              for k in (3, 5, 10)}))
        if num % 20 == 0:
            print(f"evaluated {num}/137", flush=True)
    summary = summarize_norms(rows, cases)
    summary30 = summarize_norms(rows30, cases)
    assert summary["baseline"]["context"]["hierarchy_found"] == 108
    assert summary30["baseline"]["context"]["hierarchy_found"] == 115
    article_summary = {}
    for method in sorted({r["method"] for r in article_rows}):
        rr = [r for r in article_rows if r["method"] == method]
        assert len(rr) == 137
        article_summary[method] = {str(k): {key: statistics.mean(r["metrics"][str(k)][key] for r in rr)
                                          for key in ("hit", "recall", "ndcg")} for k in (3, 5, 10)}
    dump_rows(OUT / "norm_cases.jsonl", rows)
    dump_rows(OUT / "norm_cases_slots30.jsonl", rows30)
    dump_rows(OUT / "article_cases.jsonl", article_rows)
    dump(OUT / "summary.json", dict(norms=summary, norms_slots30=summary30, articles=article_summary))
    used.update(ROOT / p for p in (
        "scripts/query_features_v14.py", "scripts/eval_query_features_v14.py",
        "scripts/eval_exact_norm_current_v3.py", "scripts/eval_exact_norm_funnel.py",
        "scripts/eval_norm_search_ablation_v4.py", "scripts/eval_norm_budget_v5.py",
        "scripts/eval_norm_lexical_overlap_v8.py", "scripts/eval_norm_candidate_pools_v7.py",
        "scripts/eval_norm_ranking_metrics.py", "scripts/eval_norm_fragment_diversity_v10.py",
        "scripts/eval_article_dense_reserve_dev.py", "scripts/eval_article_length_penalty_dev.py",
        "scripts/eval_article_verbatim_bm25_dev.py", "scripts/run_frozen_article_rrf.py",
        "scripts/validate_article_top5_selection_dev.py", "src/index/article_cards.py",
        "src/index/article_condition.py", "src/index/bm25.py", "src/index/dense.py"))
    manifest = dict(protocol=PROTOCOL, inputs=hashes, model_hash=model_hash,
                    sources={str(p.relative_to(ROOT)): e.norm.sha256(p) for p in sorted(used)},
                    outputs={name: e.norm.sha256(OUT / name) for name in
                             ("protocol.json", "input_views.jsonl", "norm_cases.jsonl", "norm_cases_slots30.jsonl", "article_cases.jsonl", "summary.json")})
    dump(OUT / "manifest.json", manifest)
    report()
    print("COMPLETE", flush=True)


def summarize_norms(rows, cases):
    summary = metrics.summarize(rows)
    by_key = {(r["case_id"], r["method"]): r for r in rows}
    for method, result in summary.items():
        rr = [r for r in rows if r["method"] == method]
        gain, loss = [], []
        for r in rr:
            before = set(by_key[r["case_id"], "baseline"]["found"])
            gain += [(r["case_id"], n) for n in sorted(set(r["found"]) - before)]
            loss += [(r["case_id"], n) for n in sorted(before - set(r["found"]))]
        result.update(pool_found=sum(len(r["pool_found"]) for r in rr), gains=gain, losses=loss,
                      mean_chunks=statistics.mean(len(r["selected"]) for r in rr))
        result["recall_ci"] = asdict(e.paired_group_bootstrap(
            [by_key[r["case_id"], "baseline"]["context"]["hierarchy_recall"] for r in rr],
            [r["context"]["hierarchy_recall"] for r in rr],
            [cases[r["case_id"]]["case_group_id"] for r in rr], samples=2000))
    return summary


def report():
    m = json.loads((OUT / "manifest.json").read_text())
    for name, digest in m["outputs"].items():
        assert e.norm.sha256(OUT / name) == digest, name
    data = json.loads((OUT / "summary.json").read_text())
    views = e.norm.read_jsonl(OUT / "input_views.jsonl")
    removed = Counter(edit["reason"] for r in views for edit in r["edits"] + r["claim_edits"])
    changed = sum(bool(r["edits"] or r["claim_edits"]) for r in views)
    feature_cases = sum(bool(r["features"]["evidence"]) for r in views)
    lines = ["# Предобработка доводов и признаки запроса · dev v14", "",
             "129 кейсов /164 точные нормы; отдельно 137 кейсов поиска статей. Только dev. "
             "Полные исходные запросы и gold сохранены. Никаких выводов ФАС или gold-ID при построении признаков.", "",
             "## Протокол", "",
             "Поиск норм: прежние top-5 статей, m700, dense 8192, фиксированные представители норм по исходному BM25. "
             "Пул top-40 + до 10 IDF-кандидатов; IDF использует исходный довод во всех вариантах. "
             "Штраф cost^0.25, 20 чанков /3000 оценочных токенов ceil(chars/3), без оформления. "
             "Baseline воспроизведён покейсово по пулу и контексту (108/164).", "",
             "Поиск статей пересчитан отдельно: исходные dense-карточки при окне документа 512, "
             "полные статьи для BM25 b=1 с прежним логарифмическим штрафом, RRF и прежнее правило top-5. "
             "Исходные dense/BM25/финальные top-10 воспроизведены для каждого из 137 ID. "
             "Эти новые статьи не подаются в эксперимент поиска норм.", "",
             "`clean_bm25` меняет только BM25; `clean_dense` — только dense; `clean_all` — оба канала. "
             "`binary_bm25`: один голос на термин; `log_bm25`: 1+ln(tf_query); `clean_log_bm25` и "
             "`clean_all_log` объединяют соответствующие изменения. Вес в документе не меняется.", "",
             "`evidence_dense`: дополнительный dense-RRF голос 0.25 от полных абзацев с сигналами документа/объекта "
             "и заявленного дефекта плюс предшествующий предметный абзац. В запрос добавлены подписи полей. "
             "`pair_fields`: мягкая надбавка до 15% за совпадение полей объекта и документа с собственным текстом нормы; "
             "заявленный дефект не используется как доказанное отношение. `combined`: clean_all_log + оба признаковых сигнала "
             "для норм, для статей только дополнительный dense. Веса заданы до прогона.", "",
             "## Аудит преобразований", "",
             f"Удаляемые технические фрагменты найдены в {changed}/137 кейсах: {dict(removed)}. "
             f"Подтверждающие абзацы для признаков выделены в {feature_cases}/137. "
             "Разметка Markdown и пробелы нормализуются дополнительно. Числа, даты, отрицания, регистрационные номера "
             "и email внутри содержательного текста сохраняются. Ссылки на статьи не восстанавливаются.", "",
             "Исходные координаты и точные цитаты для удалений/признаков, полный и очищенный довод, "
             "структурированное представление и размеры dense-окон записаны в input_views.jsonl. "
             "Длинные запросы покрываются окнами 8192 без усечения. Признаки означают текстовый сигнал; "
             "они не устанавливают наличие юридического нарушения.", "",
             "## Нормы: фиксированные top-5 статей", "",
             "Строгие macro Hit/Recall/NDCG@10 по уникальным norm_id до упаковки. "
             "Контекст hier допускает дочерний пункт для gold-части; strict требует ID. "
             "Все нормы — число полностью покрытых кейсов из 129.", "",
             "| Метод | Hit@10 | Recall@10 | NDCG@10 | Пул hier | Контекст hier / strict | Все нормы | Текст | + / − |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        s = data["norms"][method]; r = s["ranking"]["10"]; c = s["context"]
        lines.append(f"| {method} | {r['hit']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} | "
                     f"{s['pool_found']}/164 | {c['hierarchy_found']} / {c['strict_found']} | "
                     f"{round(c['hierarchy_all']*129)}/129 | {c['coverage']:.4f} | {len(s['gains'])} / {len(s['losses'])} |")
    lines += ["", "## Контроль при 30 чанках /3000 токенов", "",
              "Те же рейтинги и запросы, изменён только лимит мест. База 115/164 воспроизведена покейсово по v11.", "",
              "| Метод | Контекст hier / strict | Все нормы | Текст | + / − к базе 30 |",
              "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        s = data["norms_slots30"][method]; c = s["context"]
        lines.append(f"| {method} | {c['hierarchy_found']} / {c['strict_found']} | {round(c['hierarchy_all']*129)}/129 | "
                     f"{c['coverage']:.4f} | {len(s['gains'])} / {len(s['losses'])} |")
    lines += ["", "## Статьи: отдельный эксперимент", "", "| Метод | Hit@5 | Recall@5 | NDCG@5 | Recall@10 |",
              "|---|---:|---:|---:|---:|"]
    for method, s in data["articles"].items():
        r = s["5"]
        lines.append(f"| {method} | {round(r['hit']*137)}/137 | {r['recall']:.4f} | {r['ndcg']:.4f} | {s['10']['recall']:.4f} |")
    lines += ["", "## Парные изменения норм", ""]
    for method in METHODS:
        if method == "baseline":
            continue
        s = data["norms"][method]
        gain = Counter(n.split(":art.")[-1] for _, n in s["gains"])
        loss = Counter(n.split(":art.")[-1] for _, n in s["losses"])
        lines += [f"- `{method}`: приобретено {dict(gain)}; потеряно {dict(loss)}. "
                  f"Парный групповой bootstrap изменения macro hierarchy recall контекста: {s['recall_ci']}."]
    lines += ["", "Интервалы описательные: варианты исследуются на одном dev после многих предыдущих экспериментов. "
              "Gold неполон для всех допустимых цитат; отсутствие ID в gold не доказывает нерелевантность нормы. "
              "Скорость новых представлений отдельно не измерялась. Совместное изменение поиска статей и норм "
              "не оценено; выигрыш двух этапов нельзя складывать. Baseline автоматически не заменяется.", "",
              "## Интерпретация и разбор ошибок", "",
              "**Новая база не выбрана.** Ни один вариант не улучшил одновременно ранжирование, покрытие "
              "контекста и контроль с 30 местами. Правила извлечения признаков после просмотра результатов не менялись.", "",
              "### Повторы слов несут полезный сигнал", "",
              "Binary BM25 увеличил доступность gold в пуле с 119 до 127, но снизил покрытие контекста "
              "со 108 до 101. Все 12 потерянных норм остались в пуле: проблема в их порядке и упаковке. "
              "Например, 42:ch.2:p.3 в 202600132489020697 опустилась с позиции 13 на 28, "
              "а в 202600132489020699 — с 6 на 22. При 30 местах результат 104 против 115: "
              "одним увеличением числа мест потери не исправляются. Log TF мягче, но тоже ухудшает контекст "
              "до 105. Глобально считать повторения мусором нельзя.", "",
              "### Очистка чувствительна к представлению запроса", "",
              "В 202600114959014109 удалена техническая шапка формы (2109 символов); "
              "42:ch.2:p.1 ушла с позиции 5 за пределы пула. Это показывает зависимость текущего поиска "
              "от сопутствующего текста, а не содержательность самой шапки. Для двух других потерь clean_dense "
              "(202600132489021024, 33:ch.1:p.1 и 202600187298008659, 42:ch.1:p.9) удалений по правилам "
              "не было: менялись Markdown и пробелы. Позиции 23→24 и 24→27 показывают чувствительность "
              "к небольшим перестановкам у границы бюджета. Очистка только BM25 сохранила покрытие норм.", "",
              "### Совпадение полей пока слишком грубое", "",
              "Pair fields даёт 109 вместо 108 норм при 20 местах, но число полностью покрытых кейсов "
              "остаётся 79. В 202600134046002693 появляется 31:ch.4 (29→21), одновременно теряется "
              "42:ch.1:p.12 (22→24). Регулярное выражение узнаёт «требования к участникам», но пропускает "
              "«требования, предъявляемые к участникам» в п.12. Тематически близкие нормы получают "
              "разные бонусы из-за формулировки. При 30 местах получается 115, как у базы, с одной заменой. "
              "Это не устойчивое подтверждение пользы текущего признака.", "",
              "### Подтверждающие абзацы улучшают верх рейтинга, но теряют связи", "",
              "Evidence dense повышает Recall@10 с 0.4302 до 0.4690 и NDCG@10 с 0.2722 до 0.2905, "
              "но итоговый контекст содержит 107 вместо 108 норм (109 вместо 115 при 30 местах). "
              "42:ch.1:p.12 опускается 20→27 в 202600105694001068 и 22→28 в 202600134046002693. "
              "Возможное объяснение: представление выделяет само требование, но слабее передаёт обязанность "
              "указать его в извещении; это гипотеза по ошибкам, не установленная причинность.", "",
              "На уровне статей evidence dense добавляет статью 7 в top-5 для 202600114959013689, "
              "но теряет статью 14 для 202600187298008615. Во втором случае заголовок «Неприменение "
              "национального режима» есть в полном доводе, однако извлекатель не связал его с последующим "
              "описанием: предметные поля пусты, выделено только извещение. Hit@5 вырос 129→130, "
              "Recall@5 — 0.8905→0.8942; этих небольших изменений недостаточно для замены базы.", "",
              "### Следующее направление", "",
              "Сохранить полный довод основным входом. Отдельно улучшать извлечение связанных полей: "
              "что требуется, в каком документе, какое действие оспаривается, к какому заголовку относится "
              "абзац. Сначала проверить полноту и точность такого извлечения по исходным цитатам, затем "
              "использовать его как дополнительное представление. Не вводить обязательную фильтрацию "
              "кандидатов по текущим regex-флагам. Для новых вариантов отдельно контролировать верх рейтинга "
              "и покрытие после упаковки: улучшение первого не гарантирует улучшения второго.", "",
              "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.eval_query_features_v14",
              ".venv/bin/python -m scripts.eval_query_features_v14 --report-only", "```", "",
              "Кеши и покейсовые результаты: data/analysis/query_features_v14/. "
              "manifest.json фиксирует SHA-256 исходных данных, кода, модели, использованных векторов и результатов. "
              "Повторный запуск использует кеш по хешу текста/модели/окна/префикса.", ""]
    REPORT.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    report() if args.report_only else main()
