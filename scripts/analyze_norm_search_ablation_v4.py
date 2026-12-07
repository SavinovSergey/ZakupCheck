"""Summarize paired wins, losses, and remaining errors of the fixed v4 ablations."""

from collections import Counter, defaultdict
import json
import statistics

from scripts import eval_norm_search_ablation_v4 as experiment


def main():
    folder = experiment.DIR
    meta = json.loads((folder / "results.meta.json").read_text())
    trace = folder / "results.jsonl"
    assert experiment.norm.sha256(trace) == meta["trace_sha256"]
    rows = experiment.norm.read_jsonl(trace)
    summary = meta["summary"]
    baseline = {(r["case_id"], r["gold_norm_id"]): r for r in rows if r["method"] == "baseline"}
    best = max(summary, key=lambda m: (summary[m]["norms"], summary[m]["all_cases"], summary[m]["strict"], -len(m)))
    methods = list(dict.fromkeys(["baseline", "fragments", "context", "dense_reserve", "tail",
                                 "fragments_context_dense_reserve_tail", best]))
    lines = ["# Парный разбор эксперимента поиска норм v4", "",
             "Сопоставлены одинаковые 164 нормы в 129 dev-кейсах. Победитель выбран по этому dev "
             "среди заранее фиксированных вариантов; независимой оценки здесь нет.", "",
             "| Метод | Нормы | Все нормы кейса | Строгий ID | Покрытие | + / − |",
             "|---|---:|---:|---:|---:|---:|"]
    for method in methods:
        s = summary[method]
        lines.append(f"| {method} | {s['norms']} | {s['all_cases']} | {s['strict']} | "
                     f"{s['coverage']:.3f} | +{s['gain']}/−{s['loss']} |")
    lines += ["", f"Наибольшее число норм в бюджете: `{best}`.", "",
              "## Нормы, у которых изменилось попадание", "",
              "| Метод | Норма | Добавлено | Потеряно | Групп с изменением |", "|---|---|---:|---:|---:|"]
    details = []
    for method in methods[1:]:
        changes = defaultdict(list)
        for r in rows:
            if r["method"] != method:
                continue
            old = baseline[r["case_id"], r["gold_norm_id"]]
            if r["budget_hit"] != old["budget_hit"]:
                changes[r["gold_norm_id"]].append(r)
                details.append({"case_id": r["case_id"], "case_group_id": r["case_group_id"],
                                "gold_norm_id": r["gold_norm_id"], "method": method,
                                "change": "gain" if r["budget_hit"] else "loss",
                                "old_rank": old["hierarchy_rank"], "new_rank": r["hierarchy_rank"],
                                "old_coverage": old["span_coverage_budget"], "new_coverage": r["span_coverage_budget"],
                                "strict_hit": r["strict_budget_hit"]})
        for nid, rr in sorted(changes.items(), key=lambda item: (-len(item[1]), item[0])):
            lines.append(f"| {method} | {nid.split(':', 2)[2]} | {sum(r['budget_hit'] for r in rr)} | "
                         f"{sum(not r['budget_hit'] for r in rr)} | {len({r['case_group_id'] for r in rr})} |")
    best_rows = [r for r in rows if r["method"] == best]
    losses = Counter(r["first_loss"] for r in best_rows)
    lines += ["", "## Остаточные потери варианта с максимумом попаданий", "",
              "| Причина | Норм |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in losses.items()]
    by_norm = defaultdict(list)
    for r in best_rows:
        by_norm[r["gold_norm_id"]].append(r)
    lines += ["", "| Норма | Найдена / всего | Промахов при найденной статье |", "|---|---:|---:|"]
    for nid, rr in sorted(by_norm.items(), key=lambda item: (-sum(not r["budget_hit"] for r in item[1]), item[0]))[:10]:
        count = sum(r["first_loss"] in {"chunk_top20_miss", "budget_miss"} for r in rr)
        lines.append(f"| {nid.split(':', 2)[2]} | {sum(r['budget_hit'] for r in rr)}/{len(rr)} | {count} |")
    gains = [r for r in details if r["method"] == best and r["change"] == "gain"]
    if best == "baseline":
        lines += ["", "Ни один новый вариант не превзошёл исходный baseline. "
                  "Строгий ID и среднее покрытие у всех новых вариантов также ниже."]
    else:
        lines += ["", f"Из {len(gains)} новых попаданий строгий ID есть у "
                  f"{sum(r['strict_hit'] for r in gains)}; покрытие исходного интервала ≥0,5 — у "
                  f"{sum(r['new_coverage'] >= .5 for r in gains)}."]
    lines += ["",
              "Для tail-прогонов chunk_top20_miss включает нормы найденной статьи, "
              "которые не прошли ограниченный добор из статей 6–10. Такой кандидат может "
              "вообще отсутствовать в итоговом списке, а не только иметь ранг ниже 20.", ""]
    payloads = [json.loads(p.read_text()) for p in sorted(folder.glob("case_*.json"))]
    _, cases, _, chunks, units, _ = experiment.inputs.load_inputs()
    chunks_by_id = {c.chunk_id: c for c in chunks}
    counters = Counter()
    for payload in payloads:
        golds = experiment.norm.resolved_gold_units(cases[payload["case_id"]], units)
        for result in payload["case_results"]:
            if result["method"] not in {"tail", "dense_reserve"}:
                continue
            kind = "tail" if result["method"] == "tail" else "dense"
            for cid in result["inserted"][kind]:
                counters[kind + "_inserted"] += 1
                counters[kind + "_matches_gold"] += any(experiment.norm.is_match(g, chunks_by_id[cid], units) for g in golds)
    lines += ["## Почему резервирование не помогло", "",
              f"Tail добавил {counters['tail_inserted']} чанков (2 на кейс); "
              f"совпали с gold {counters['tail_matches_gold']}. При этом потеряны 8 ранее "
              "найденных норм. Отсутствие gold-совпадения не доказывает юридическую "
              "бесполезность каждой добавленной нормы, но целевая метрика не улучшилась.", "",
              f"Dense-резерв переместил {counters['dense_inserted']} кандидата; "
              f"{counters['dense_matches_gold']} совпали с gold, однако большинство уже "
              "находилось в исходном бюджете. Итог +2/−4. Все четыре потери этого варианта "
              "и все восемь потерь tail остались в top-20, но не вошли в бюджет. "
              "Резерв позиций без учёта стоимости цитат расходует контекст и вытесняет полезные нормы.", ""]
    ranks_path = folder / "channel_ranks.json"
    if ranks_path.exists():
        channel_ranks = {(r["case_id"], r["gold_norm_id"]): r for r in json.loads(ranks_path.read_text())}
        lines += ["## Где ослабляется сигнал п. 1 ч. 2 ст. 42", "",
                  "Медианы ранга среди представителей norm_id; только вхождения, "
                  "потерянные соответствующим новым вариантом относительно baseline.", "",
                  "| Вариант | Потерь пункта | Полный RRF | Исходный dense | Исходный BM25 | Лучший claim | Лучший фрагмент | Контекстный RRF |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method in ("fragments", "context"):
            rr = [channel_ranks[r["case_id"], r["gold_norm_id"]] for r in details
                  if r["method"] == method and r["change"] == "loss"
                  and r["gold_norm_id"].endswith(":art.42:ch.2:p.1")]
            values = [statistics.median(r[k] for r in rr) for k in
                      ("full", "raw_dense", "raw_bm25", "claim_best", "fragment_best", "context")]
            lines.append(f"| {method} | {len(rr)} | " + " | ".join(f"{v:g}" for v in values) + " |")
        lines += ["", "У потерянного пункта сильный исходный dense-сигнал. Отдельный claim "
                  "и контекстное представление ранжируют его слабее. Поэтому результат "
                  "объединённого fragments-варианта нельзя приписывать одной нарезке: "
                  "одновременно был добавлен claim. Раздельные диагностические контроли "
                  "приведены в [отчёте по каналам](norm_query_channels_v4.md).", ""]
    fragment_counts = [len(p["query_views"]["fragments"]) for p in payloads]
    lines += [f"Фрагментов довода: всего {sum(fragment_counts)}, медиана {statistics.median(fragment_counts):g}, "
              f"максимум {max(fragment_counts)} на кейс. Это дополнительная стоимость кодирования "
              "к полному запросу и claim; latency отдельно не бенчмаркировалась.", "",
              "Воспроизведение: `.venv/bin/python -m scripts.analyze_norm_search_ablation_v4`.", "",
              f"SHA trace: `{meta['trace_sha256']}`.", ""]
    (folder / "paired_changes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in details))
    report = experiment.inputs.ROOT / "evals/reports/norm_search_ablation_v4_errors.md"
    report.write_text("\n".join(lines))
    print(report)
    print("best:", best, summary[best])


if __name__ == "__main__":
    main()
