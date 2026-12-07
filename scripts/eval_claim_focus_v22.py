"""Dev-only lexical ablation for claim-aligned complaint windows.

Frozen dense vectors, top-5 articles, norm representatives, costs and packer.
Only the BM25 query and/or the existing lexical-overlap query change.
"""

from collections import Counter, defaultdict
import json
import math
import random
import re
import statistics

import numpy as np

from scripts import eval_norm_sibling_contrast_v20 as prior
from scripts.claim_focus_v22 import extract
from scripts import query_features_v14 as qf
from index.dense import cache_paths


e, v = prior.e, prior.v
ROOT = prior.ROOT
OUT = e.inputs.ANALYSIS / "claim_focus_v22"
REPORT = ROOT / "evals/reports/claim_focus_v22.md"
AUDIT = ROOT / "evals/reports/claim_focus_v22_audit.json"
METHODS = ("baseline", "focus_bm25", "focus_overlap", "focus_both")


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def normalized(argument):
    return " ".join(re.sub(r"\d+", "0", argument.lower()).split())


def audit_sample():
    # Preserve the source JSONL order used when the manual sample was drawn.
    source_queries = [r for r in e.norm.read_jsonl(
        e.inputs.ANALYSIS / "article_condition_queries.jsonl") if r["split"] == "dev"]
    excluded = {"202600120047002401", "202600141185001580", "202600114959013896",
                "202682203297000189", "202600125828001920", "fas_2026_59011823",
                "202600187298008783", "202600134025002367", "202600132489018861",
                "202600114959014058", "202600132489020467", "202600132489020528"}
    seen, candidates = set(), []
    for query in source_queries:
        cid = query["case_id"]
        if cid in excluded:
            continue
        key = normalized(qf.prepare(query["blind_query"])["argument"])
        if key in seen:
            continue
        seen.add(key)
        candidates.append(cid)
    random.Random(2207).shuffle(candidates)
    expected = candidates[:16]
    review = json.loads(AUDIT.read_text())
    assert [r["case_id"] for r in review["reviews"]] == expected
    counts = Counter(r["label"] for r in review["reviews"])
    assert counts == {"usable": 10, "partial": 4, "wrong": 2}
    return review, counts


def main():
    OUT.mkdir(exist_ok=True)
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    review, audit_counts = audit_sample()
    manifest = json.loads((prior.FROZEN / "manifest.json").read_text())
    assert hashes == manifest["inputs"]
    expected = {r["case_id"]: r for r in e.norm.read_jsonl(prior.FROZEN / "norm_cases.jsonl")
                if r["method"] == "baseline"}
    assert len(expected) == 129
    old_meta = json.loads((v.v8.v7.v6.b5.OUT / "meta.json").read_text())
    original = json.loads((e.DIR / "results.meta.json").read_text())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(raw_path) == old_meta["raw_vectors_sha256"]
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    bm25 = e.Bm25Index(chunks)._bm25
    vocab, idf, _ = v.v8.build_lexicon(units)
    costs = {i: max(1, math.ceil(len(c.text) / 3)) for i, c in enumerate(chunks)}
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        for article in {e.article_key(n) for n in chunk.norm_ids}:
            by_article[article].append(i)

    rows, views = [], []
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
            assert e.norm.sha256(path) == old_meta["query_vectors_sha256"][name]
            vectors.append(np.load(path, allow_pickle=False))
        dense = (raw @ e.normalize(np.stack(vectors)).T).max(axis=1)
        original_bm25 = bm25.get_scores(e.tokenize(query["blind_query"]))
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        reps = v.v8.v7.representatives(chunks, indices, original_bm25, articles)
        argument = qf.prepare(query["blind_query"])["argument"]
        focused = extract(query["blind_query"])
        focus_text = focused["focus"] if focused["usable"] else argument
        focus_bm25 = bm25.get_scores(e.tokenize(focus_text)) if focused["usable"] else original_bm25
        views.append(dict(case_id=cid, case_group_id=cases[cid]["case_group_id"],
                          usable=focused["usable"], argument_chars=focused["argument_chars"],
                          claim_chars=focused["claim_chars"], focus_chars=focused["focus_chars"],
                          windows_total=focused["windows_total"], selected=focused["selected"]))
        settings = {
            "baseline": (original_bm25, argument),
            "focus_bm25": (focus_bm25, argument),
            "focus_overlap": (original_bm25, focus_text),
            "focus_both": (focus_bm25, focus_text),
        }
        golds = e.norm.resolved_gold_units(cases[cid], units)
        for method, (lexical, overlap_text) in settings.items():
            pool, scores = v.make_pool(chunks, indices, dense, lexical, reps,
                                       overlap_text, vocab, idf)
            order, selected = v.v8.order_and_pack(pool, scores, costs)
            if method == "baseline":
                assert [chunks[i].chunk_id for i in pool] == expected[cid]["pool"], cid
                assert [chunks[i].chunk_id for i in order] == expected[cid]["chunk_order"], cid
                assert [chunks[i].chunk_id for i in selected] == expected[cid]["selected"], cid
            assert len(selected) <= 20 and sum(costs[i] for i in selected) <= 3000
            found = [g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units)
                                                     for i in selected)]
            pool_found = [g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units)
                                                          for i in pool)]
            norm_order = v.metrics.unique_norms(order, chunks)
            rows.append(dict(case_id=cid, case_group_id=cases[cid]["case_group_id"],
                             method=method, used_focus=focused["usable"],
                             pool=[chunks[i].chunk_id for i in pool],
                             selected=[chunks[i].chunk_id for i in selected],
                             found=found, pool_found=pool_found,
                             ranking=v.metrics.ranking_metrics(norm_order, golds, units),
                             context=v.metrics.context_metrics(selected, chunks, golds, units)))
        if number % 25 == 0:
            print(f"processed {number}/{len(queries)}", flush=True)
    assert len(rows) == 129 * len(METHODS)
    by_key = {(r["case_id"], r["method"]): r for r in rows}
    summary = {}
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        gains, losses, pool_gains, pool_losses = [], [], [], []
        for r in subset:
            before = by_key[r["case_id"], "baseline"]
            gains += [(r["case_id"], n) for n in sorted(set(r["found"]) - set(before["found"]))]
            losses += [(r["case_id"], n) for n in sorted(set(before["found"]) - set(r["found"]))]
            pool_gains += [(r["case_id"], n) for n in sorted(set(r["pool_found"]) - set(before["pool_found"]))]
            pool_losses += [(r["case_id"], n) for n in sorted(set(before["pool_found"]) - set(r["pool_found"]))]
        summary[method] = dict(
            found=sum(len(r["found"]) for r in subset),
            strict_found=sum(r["context"]["strict_found"] for r in subset),
            pool_found=sum(len(r["pool_found"]) for r in subset),
            all_cases=sum(len(r["found"]) == len(e.norm.resolved_gold_units(cases[r["case_id"]], units))
                          for r in subset),
            coverage=statistics.mean(r["context"]["coverage"] for r in subset),
            ranking={str(k): {metric: statistics.mean(r["ranking"][str(k)][metric] for r in subset)
                              for metric in ("hit", "recall", "ndcg")} for k in (3, 5, 10)},
            gains=sorted(gains), losses=sorted(losses),
            pool_gains=sorted(pool_gains), pool_losses=sorted(pool_losses),
            changed_cases=sum(r["selected"] != by_key[r["case_id"], "baseline"]["selected"]
                              for r in subset))
    assert summary["baseline"]["found"] == 108
    assert summary["baseline"]["pool_found"] == 119
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "views.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in views))
    dump(OUT / "summary.json", dict(variants=summary, audit_counts=audit_counts,
                                    focus_usable=sum(r["usable"] for r in views),
                                    focus_fallback=sum(not r["usable"] for r in views)))
    dump(OUT / "manifest.json", dict(inputs=hashes, article_top=5, slots=20, tokens=3000,
                                      frozen_sha=e.norm.sha256(prior.FROZEN / "norm_cases.jsonl"),
                                      audit_sha=e.norm.sha256(AUDIT), raw_sha=e.norm.sha256(raw_path),
                                      code_sha={name: e.norm.sha256(ROOT / "scripts" / name)
                                                for name in ("claim_focus_v22.py", "eval_claim_focus_v22.py")},
                                      outputs={name: e.norm.sha256(OUT / name)
                                               for name in ("cases.jsonl", "views.jsonl", "summary.json")}))
    report(summary, audit_counts, views)
    print(REPORT)


def report(summary, audit_counts, views):
    lines = ["# Поиск норм по фрагменту довода, связанному с claim · dev v22", "",
             "129 кейсов /164 gold-нормы. Зафиксированы top-5 статей, m700, dense 8192, "
             "представители норм по исходному BM25, 20 чанков /3000 оценочных токенов. "
             "Изменяется только лексический запрос BM25 и/или IDF-overlap. Holdout и генератор не использованы.", "",
             "## Извлечение и ручной аудит", "",
             "Довод разбит на окна до 800 символов. Два окна с наибольшим совпадением "
             "пятибуквенных основ слов с проверенным claim выбираются с мягким приоритетом "
             "признаков оспаривания. Исходные смещения и цитаты сохранены. Если выбранный текст "
             "короче 200 символов, не содержит признака оспаривания или общих слов с claim, "
             "используется полный довод.", "",
             "До расчёта метрик вручную просмотрены 16 уникальных по нормализованному тексту "
             "доводов, отобранных фиксированным seed=2207 без 12 примеров разработки извлекателя. "
             f"Пригодных: {audit_counts['usable']}, частичных: {audit_counts['partial']}, "
             f"ошибочных: {audit_counts['wrong']}. Два явных сбоя: правовая цитата вместо "
             "оспариваемого условия и повтор строки инструкции. Это небольшой диагностический "
             "аудит, не оценка точности на независимом датасете.", "",
             f"Фокус использован в {sum(r['usable'] for r in views)}/129 кейсах; "
             f"в {sum(not r['usable'] for r in views)} сработал возврат к полному доводу. "
             "Ручные метки и причины: `evals/reports/claim_focus_v22_audit.json`.", "",
             "## Поиск норм", "",
             "| Метод | Пул /164 | Контекст hier / strict | Все нормы /129 | Покрытие текста | Hit@10 | Recall@10 | NDCG@10 | +/− контекст |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        s = summary[method]
        r = s["ranking"]["10"]
        lines.append(f"| {method} | {s['pool_found']} | {s['found']} / {s['strict_found']} | "
                     f"{s['all_cases']} | {s['coverage']:.4f} | {r['hit']:.4f} | "
                     f"{r['recall']:.4f} | {r['ndcg']:.4f} | "
                     f"+{len(s['gains'])}/−{len(s['losses'])} |")
    lines += ["", "Метрики @10 относятся к уникальным norm_id перед упаковкой, "
              "контекст учитывает иерархическое совпадение и отдельно строгий ID. "
              "Покейсовые изменения и извлечённые исходные цитаты находятся в `data/analysis/claim_focus_v22/`.", "",
              "## Разбор изменений", "",
              f"Замена только BM25 даёт +{len(summary['focus_bm25']['gains'])}/"
              f"−{len(summary['focus_bm25']['losses'])} gold-вхождений в контексте. "
              "Новые попадания: ст. 33 ч. 1 п. 1, ст. 31 ч. 6 и ст. 31 ч. 4. "
              "Среди потерь два попадания ст. 42 ч. 2 п. 4 и другие нормы, "
              "связывающие оспариваемое условие с обязанностью заказчика. "
              "Например, в `202600116297003620` извлечён фрагмент о завышенном пороге "
              "оценки опыта, но п. 4 выпал из контекста: одного локального условия "
              "недостаточно для стабильного ранжирования нормы о порядке оценки.", "",
              f"Замена только IDF-overlap даёт +{len(summary['focus_overlap']['gains'])}/"
              f"−{len(summary['focus_overlap']['losses'])}: итоговое число 108 не меняется, "
              "но пул уменьшается 119→116 и Recall@10 снижается. Совместная замена "
              "теряет 10 gold-вхождений относительно базы. В `202600148375000559` "
              "фокусом выбран фрагмент цитаты подзаконного акта, а не утверждение "
              "заявителя: формальная связь с claim не гарантирует нужную роль текста.", "",
              "## Решение", "",
              "Текущий фокус нельзя применять как замену полного довода в BM25 или "
              "IDF-overlap. Полный довод сохраняет полезные указания на роль нормы и "
              "документ закупки. Граница качества самого извлечения тоже не пройдена: "
              "ручной аудит содержит частичные и ошибочные фрагменты, а возврат к "
              "полному доводу не ловит все правовые цитаты. Извлекатель и пороги "
              "дорабатывались на dev, поэтому результаты исследовательские. "
              "Следующая проверка должна распознавать утверждение заявителя и "
              "цитату спорного условия отдельно, сохраняя исходные абзацы и полный "
              "довод в поиске. Holdout для настройки не использован.", "",
              "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_claim_focus_v22", "```", ""]
    REPORT.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
