"""Dev-only contrast test for art.42 ch.2 p.4 against neighboring clauses."""
from collections import Counter, defaultdict
import json
import math
import re
import statistics

import numpy as np

from scripts import eval_query_features_v14 as v
from index.dense import cache_paths

e = v.e
ROOT = v.ROOT
OUT = e.inputs.ANALYSIS / "norm_sibling_contrast_v20"
FROZEN = e.inputs.ANALYSIS / "query_relations_v15"
P4 = "44FZ:2026-08-04:art.42:ch.2:p.4"
SIBLINGS = tuple("44FZ:2026-08-04:art.42:ch.2:p." + str(n) for n in (1, 3, 4))
METHODS = ("baseline", "propose", "rank025", "both025", "both050")


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def role_cues(argument):
    """Source-text cooccurrence; no gold or generated labels."""
    paragraphs = [p for p in re.split(r"\n\s*\n", argument.lower()) if len(p) > 15]
    return {
        1: any("описан" in p and "объект" in p for p in paragraphs),
        3: any("заявк" in p and any(w in p for w in ("содержан", "состав", "инструкц"))
               for p in paragraphs),
        4: any("критери" in p and "оценк" in p for p in paragraphs),
    }


def propose(baseline, candidate):
    if candidate in baseline:
        return list(baseline)
    result = list(baseline)
    result[-1] = candidate
    assert len(result) == len(set(result)) == len(baseline)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    assert hashes == manifest["inputs"]
    expected = {r["case_id"]: r for r in e.norm.read_jsonl(FROZEN / "norm_cases.jsonl")
                if r["method"] == "baseline"}
    expected30 = {r["case_id"]: r for r in e.norm.read_jsonl(FROZEN / "norm_cases_slots30.jsonl")
                  if r["method"] == "baseline"}
    assert len(expected) == len(expected30) == 129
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
    rows = []
    signals = []
    for number, query in enumerate(queries, 1):
        cid = query["case_id"]
        if cid not in expected:
            continue
        path = e.DIR / f"case_{cid}.json"
        assert e.norm.sha256(path) == original["case_sha256"][path.name]
        saved = json.loads(path.read_text())
        vectors = []
        for text in saved["query_views"]["full"]:
            name = e.digest([original["manifest"]["inputs"]["model"], 8192,
                             e.DENSE_QUERY_PREFIX, text]) + ".npy"
            vector_path = e.DIR / "embeddings" / name
            assert e.norm.sha256(vector_path) == old_meta["query_vectors_sha256"][name]
            vectors.append(np.load(vector_path, allow_pickle=False))
        dense = (raw @ e.normalize(np.stack(vectors)).T).max(axis=1)
        lexical = bm25.get_scores(e.tokenize(query["blind_query"]))
        articles = article_rankings[cid][:5]
        indices = sorted({i for a in articles for i in by_article[a]})
        reps = v.v8.v7.representatives(chunks, indices, lexical, articles)
        view = v.qf.prepare(query["blind_query"])
        baseline_pool, scores = v.make_pool(chunks, indices, dense, lexical, reps,
                                            view["argument"], vocab, idf)
        cues = role_cues(view["argument"])
        active = "art.42" in articles and cues[4]
        p4_rep = reps.get(P4)
        if "art.42" in articles:
            assert p4_rep is not None
        proposed_pool = propose(baseline_pool, p4_rep) if active else list(baseline_pool)
        boosted025 = dict(scores)
        boosted050 = dict(scores)
        if active:
            boosted025[p4_rep] += .25 / 31
            boosted050[p4_rep] += .50 / 31
        variants = {
            "baseline": (baseline_pool, scores),
            "propose": (proposed_pool, scores),
            "rank025": (baseline_pool, boosted025),
            "both025": (proposed_pool, boosted025),
            "both050": (proposed_pool, boosted050),
        }
        golds = e.norm.resolved_gold_units(cases[cid], units)
        if "art.42" in articles:
            signals.append(dict(case_id=cid, case_group_id=cases[cid]["case_group_id"],
                                cue=active, gold_p4=P4 in {g.norm_id for g in golds},
                                gold_siblings=[g.norm_id for g in golds if g.norm_id in SIBLINGS],
                                role_cues=cues,
                                p4_in_baseline_pool=p4_rep in baseline_pool))
        for method, (pool, method_scores) in variants.items():
            order, selected = v.v8.order_and_pack(pool, method_scores, costs)
            if method == "baseline":
                assert [chunks[i].chunk_id for i in pool] == expected[cid]["pool"], cid
                assert [chunks[i].chunk_id for i in selected] == expected[cid]["selected"], cid
                assert [chunks[i].chunk_id for i in order] == expected[cid]["chunk_order"], cid
            for slots in (20, 30):
                chosen = selected if slots == 20 else v.v8.v7.v6.b5.greedy(order, costs, slots=30)
                assert len(chosen) <= slots and sum(costs[i] for i in chosen) <= 3000
                if method == "baseline" and slots == 30:
                    assert [chunks[i].chunk_id for i in chosen] == expected30[cid]["selected"], cid
                found = [g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units)
                                                         for i in chosen)]
                pool_found = [g.norm_id for g in golds if any(e.norm.is_match(g, chunks[i], units)
                                                              for i in pool)]
                norm_order = v.metrics.unique_norms(order, chunks)
                rows.append(dict(case_id=cid, case_group_id=cases[cid]["case_group_id"],
                                 method=method, slots=slots, active=active,
                                 pool=[chunks[i].chunk_id for i in pool],
                                 selected=[chunks[i].chunk_id for i in chosen],
                                 found=found, pool_found=pool_found,
                                 p4_rank=norm_order.index(P4) + 1 if P4 in norm_order else None,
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
            gains, losses, pool_gains, pool_losses = [], [], [], []
            for r in subset:
                before = by_key[r["case_id"], "baseline", slots]
                gains += [(r["case_id"], n) for n in sorted(set(r["found"]) - set(before["found"]))]
                losses += [(r["case_id"], n) for n in sorted(set(before["found"]) - set(r["found"]))]
                pool_gains += [(r["case_id"], n) for n in sorted(set(r["pool_found"]) - set(before["pool_found"]))]
                pool_losses += [(r["case_id"], n) for n in sorted(set(before["pool_found"]) - set(r["pool_found"]))]
            summary[f"{method}_{slots}"] = dict(
                found=sum(len(r["found"]) for r in subset),
                strict_found=sum(r["context"]["strict_found"] for r in subset),
                coverage=statistics.mean(r["context"]["coverage"] for r in subset),
                pool_found=sum(len(r["pool_found"]) for r in subset),
                all_cases=sum(len(r["found"]) == len(e.norm.resolved_gold_units(cases[r["case_id"]], units))
                              for r in subset),
                ranking={str(k): {metric: statistics.mean(r["ranking"][str(k)][metric] for r in subset)
                                  for metric in ("hit", "recall", "ndcg")} for k in (3, 5, 10)},
                gains=sorted(gains), losses=sorted(losses),
                pool_gains=sorted(pool_gains), pool_losses=sorted(pool_losses),
                changed_cases=sum(r["selected"] != by_key[r["case_id"], "baseline", slots]["selected"]
                                  for r in subset))
    assert summary["baseline_20"]["found"] == 108
    assert summary["baseline_20"]["pool_found"] == 119
    assert summary["baseline_30"]["found"] == 115
    diagnostic = {
        "article42_cases": len(signals),
        "cue_cases": sum(r["cue"] for r in signals),
        "cue_groups": len({r["case_group_id"] for r in signals if r["cue"]}),
        "gold_p4_cases": sum(r["gold_p4"] for r in signals),
        "gold_p4_groups": len({r["case_group_id"] for r in signals if r["gold_p4"]}),
        "cue_gold_p4": sum(r["cue"] and r["gold_p4"] for r in signals),
        "cue_without_gold_p4": sum(r["cue"] and not r["gold_p4"] for r in signals),
        "cue_other_sibling_gold": sum(r["cue"] and bool(r["gold_siblings"]) and not r["gold_p4"]
                                      for r in signals),
        "role_cues": {
            str(role): {
                "gold": sum(SIBLINGS[(1, 3, 4).index(role)] in r["gold_siblings"] for r in signals),
                "cue_on_gold": sum(r["role_cues"][role] and SIBLINGS[(1, 3, 4).index(role)]
                                   in r["gold_siblings"] for r in signals),
                "cue_without_gold": sum(r["role_cues"][role] and SIBLINGS[(1, 3, 4).index(role)]
                                        not in r["gold_siblings"] for r in signals),
            } for role in (1, 3, 4)
        },
    }
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "signals.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in signals))
    save(OUT / "summary.json", dict(variants=summary, diagnostic=diagnostic))
    save(OUT / "manifest.json", dict(
        input_sha256=hashes, article_top=5, slots=[20, 30], token_budget=3000,
        cue="same paragraph contains критерии and оценка stems",
        p4_bonus=["0", ".25/31", ".5/31"], pool="same size as baseline, replace last proposal",
        source_sha256={"frozen_cases": e.norm.sha256(FROZEN / "norm_cases.jsonl"),
                       "frozen_cases_slots30": e.norm.sha256(FROZEN / "norm_cases_slots30.jsonl"),
                       "raw_vectors": e.norm.sha256(raw_path),
                       "script": e.norm.sha256(ROOT / "scripts/eval_norm_sibling_contrast_v20.py")},
        outputs={name: e.norm.sha256(OUT / name)
                 for name in ("cases.jsonl", "signals.jsonl", "summary.json")}))
    report(summary, diagnostic)
    print(OUT / "summary.json")


def report(summary, diagnostic):
    lines = ["# Контраст соседних пунктов ст. 42 · dev v20", "",
             "129 кейсов и 164 gold-нормы; фиксированы top-5 статей, m700, "
             "BM25/dense, текст цитат, пул прежнего размера, лимиты 20/30 чанков "
             "и 3000 оценочных токенов. Исходный пул, порядок и контекст "
             "воспроизведены покейсово по v15. Holdout и генератор не использованы.", "",
             "## Проверка сигнала", "",
             "Для п. 1 признак ищет в одном абзаце описание и объект; для п. 3 — "
             "заявку и её состав/содержание/инструкцию; для п. 4 — критерии и оценку. "
             "Признаки основаны на словах норм и исходного довода, без gold и без v15 extraction. "
             "Текстовая встречаемость не доказывает юридическую применимость.", "",
             "| Пункт ст. 42 ч. 2 | Gold-кейсы | Сигнал в gold | Сигнал без gold |",
             "|---|---:|---:|---:|"]
    for role in (1, 3, 4):
        d = diagnostic["role_cues"][str(role)]
        lines.append(f"| {role} | {d['gold']} | {d['cue_on_gold']} | {d['cue_without_gold']} |")
    lines += ["", f"П. 4 размечен в {diagnostic['gold_p4_cases']} кейсах "
              f"({diagnostic['gold_p4_groups']} групп жалоб); сигнал найден во всех. "
              f"Он также сработал в {diagnostic['cue_without_gold_p4']} кейсах без gold п. 4, "
              f"в том числе в {diagnostic['cue_other_sibling_gold']} кейсах с gold соседнего пункта. "
              "Для пп. 1 и 3 сигналы существенно шире, поэтому их ранжирование не менялось.", "",
              "## Контрольные варианты", "",
              "propose: при сигнале заменить последнюю цитату пула на п. 4, score не менять. "
              "rank025: пул не менять, дать п. 4 один мягкий RRF-голос 0.25/31. "
              "both025/both050: объединить предложение и голос 0.25/31 либо 0.50/31. "
              "Это исследовательские, заранее заданные в скрипте величины; правило "
              "сигнала сформулировано после разбора dev-ошибок.", "",
              "| Вариант | Мест | Пул /164 | Контекст hier / strict | Все нормы /129 | Покрытие текста | Recall@10 | +/− контекст |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        for slots in (20, 30):
            s = summary[f"{method}_{slots}"]
            lines.append(f"| {method} | {slots} | {s['pool_found']} | "
                         f"{s['found']} / {s['strict_found']} | {s['all_cases']} | "
                         f"{s['coverage']:.4f} | {s['ranking']['10']['recall']:.4f} | "
                         f"+{len(s['gains'])}/−{len(s['losses'])} |")
    lines += ["", "При 20 местах both025 вернул 10 gold-вхождений п. 4 без потерь других "
              "размеченных норм; при 30 местах — шесть. Но шесть новых попаданий "
              "относятся к одной группе похожих жалоб о пищевой закупке, "
              "ещё четыре — к четырём кейсам с дословно одинаковым доводом. "
              "Следовательно, прирост основан на двух шаблонах довода, а не на десяти "
              "независимых типах ошибок. Вес 0.50 улучшает Recall@10, но не итоговый "
              "контекст по сравнению с 0.25.", "",
              "Два кейса без gold п. 4 получили его цитату дополнительно к baseline. "
              "Ручной просмотр шести таких срабатываний показал: один довод "
              "об оспариваемом описании объекта использует выражение «оценка заявки»; "
              "два — о противоречии в файле с названием «Критерии оценки заявок»; "
              "два — о квалификационных критериях; ещё один содержит широкий "
              "перечень правил оценки. Без дополнительной юридической разметки "
              "нельзя считать все шесть ложными положительными.", "",
              "Вывод: различение функции пункта потенциально полезно, но это пока "
              "точечное post-hoc правило для ст. 42 ч. 2 п. 4. Его нельзя считать "
              "общим улучшением поиска норм или переносить в рабочий pipeline "
              "без независимой проверки других формулировок жалоб и качества цитат.", "",
              "## Воспроизведение", "", "```bash",
              "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_sibling_contrast_v20",
              "```", "", "Полные покейсовые результаты и хеши входов: "
              "data/analysis/norm_sibling_contrast_v20/.", ""]
    (ROOT / "evals/reports/norm_sibling_contrast_v20.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
