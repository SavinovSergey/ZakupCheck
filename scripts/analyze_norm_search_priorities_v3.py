"""Audit comparable saved dev runs before choosing the next norm experiment."""

from collections import Counter, defaultdict
import json

from scripts import eval_exact_norm_current_v3 as current
from scripts import eval_exact_norm_funnel as base


def key(row):
    return row["case_id"], row["gold_norm_id"]


def main():
    _, cases, rankings, chunks, units, hashes = current.load_inputs()
    historical_paths = {
        "queries": current.SOURCE_QUERIES,
        "gold": current.ANALYSIS / "simple_scenario_dev_gold_v2.jsonl",
        "article_fusion": current.FUSION, "article_bm25": current.BM25_VIEWS,
        "article_reserve": current.RESERVE, "units": current.UNITS,
        "chunks": current.EDITION / "chunks_structural_m700.jsonl",
    }
    old_cases = {r["case_id"]: r for r in base.read_jsonl(historical_paths["gold"])}
    assert set(cases) == set(old_cases)
    for case_id, case in cases.items():
        assert [u.norm_id for u in base.resolved_gold_units(case, units)] == [
            u.norm_id for u in base.resolved_gold_units(old_cases[case_id], units)]
    old_chunks = base.load_chunks(historical_paths["chunks"])
    assert len(chunks) == len(old_chunks)
    assert all((a.chunk_id, a.text, a.norm_ids) == (b.chunk_id, b.text, b.norm_ids)
               for a, b in zip(chunks, old_chunks, strict=True))
    primary_keys = {(case_id, u.norm_id) for case_id, case in cases.items()
                    if base.gold_cohort(base.resolved_gold_units(case, units)) == "all_specific"
                    for u in base.resolved_gold_units(case, units)}
    assert len(primary_keys) == 164 and len({k[0] for k in primary_keys}) == 129
    sources = {}
    for name in ("exact_norm_selected_articles_dev", "norm_dense_bm25_stages_dev",
                 "exact_norm_selected_articles_error_analysis_dev"):
        trace = current.ANALYSIS / f"{name}.jsonl"
        meta = json.loads((current.ANALYSIS / f"{name}.meta.json").read_text())
        assert meta["trace_sha256"] == base.sha256(trace)
        assert all(meta["input_sha256"][k] == base.sha256(p)
                   for k, p in historical_paths.items())
        hashes[name] = base.sha256(trace)
        sources[name] = base.read_jsonl(trace)
    saved_meta = json.loads(current.META.read_text())
    assert saved_meta["trace_sha256"] == base.sha256(current.OUT)
    assert all(saved_meta["input_sha256"][k] == v for k, v in current.EXPECTED.items())
    hashes["current_trace"] = base.sha256(current.OUT)
    short = [r for r in base.read_jsonl(current.OUT)
             if r["cohort"] == "all_specific" and r["query_variant"] == "argument_claim"]
    full = [r for r in sources["exact_norm_selected_articles_dev"] if r["cohort"] == "all_specific"]
    stages = sources["norm_dense_bm25_stages_dev"]
    for r in full + stages:
        article_rank = rankings[r["case_id"]].index(r["gold_article"]) + 1 if r["gold_article"] in rankings[r["case_id"]] else 11
        assert min(r["article_rank"], 11) == article_rank

    lines = ["# Приоритеты улучшения поиска норм · сверка текущих dev-входов", "",
             "129 кейсов / 164 gold-вхождения. Сверены SHA-256 запросов, рейтингов статей, "
             "корпуса и сохранённых trace; resolved gold совпадает с текущей разметкой. "
             "У m700 изменены только координаты: ID, тексты и norm_ids совпадают. Поэтому "
             "ранги и попадания по ID из прежних прогонов 8192 сопоставимы; старое покрытие "
             "текста здесь не переносится. Нового модельного прогона и настройки на holdout нет.", "",
             "Последний v3 — контроль с окном dense 512, а не продолжение всех прежних улучшений. "
             "В прошлых экспериментах уже были окно 8192 и отбор одного окна на норму.", "",
             "| Статей | Метод | Норм в бюджете, 512 | 8192 | Добавлено / потеряно при 8192 |",
             "|---:|---|---:|---:|---:|"]
    for n in (5, 10):
        for method in ("bm25", "dense", "rrf"):
            a = {key(r): r for r in short if r["article_source"] == f"predicted_top{n}" and r["method"] == method}
            b = {key(r): r for r in full if r["article_count"] == n and r["method"] == method}
            assert set(a) == set(b) == primary_keys
            gain = sum(b[k]["budget_hit"] and not a[k]["budget_hit"] for k in a)
            loss = sum(a[k]["budget_hit"] and not b[k]["budget_hit"] for k in a)
            if method == "bm25":
                assert all(a[k]["hierarchy_rank"] == b[k]["hierarchy_rank"] and
                           a[k]["budget_hit"] == b[k]["budget_hit"] for k in a)
            lines.append(f"| {n} | {method} | {sum(r['budget_hit'] for r in a.values())} | "
                         f"{sum(r['budget_hit'] for r in b.values())} | +{gain} / −{loss} |")
    best = [r for r in stages if r["article_count"] == 5 and
            r["local_method"] == "bm25" and r["global_method"] == "rrf"]
    assert {key(r) for r in best} == primary_keys
    baseline = {key(r): r for r in full if r["article_count"] == 5 and r["method"] == "rrf"}
    by_case = defaultdict(list)
    for r in best:
        by_case[r["case_id"]].append(r)
    lines += ["", "## Уже проверенный ориентир", "",
              f"Top-5 статей, окно 8192, одно окно на norm_id по локальному BM25 и глобальный RRF: "
              f"{sum(r['budget_hit'] for r in best)}/164 норм; все нормы в "
              f"{sum(all(r['budget_hit'] for r in rr) for rr in by_case.values())}/129 кейсов. "
              f"К плоскому RRF при тех же входах: +{sum(r['budget_hit'] and not baseline[key(r)]['budget_hit'] for r in best)} / "
              f"−{sum(not r['budget_hit'] and baseline[key(r)]['budget_hit'] for r in best)} норм. "
              "Это ориентир из сравнения dev, а не независимое подтверждение качества.", "",
              "| Исход поиска | Норм |", "|---|---:|"]
    for loss, count in Counter(r["first_loss"] for r in best).items():
        lines.append(f"| {loss} | {count} |")
    lines += ["", "| Норма | Всего | Найдена | Статья отсутствует | Ранжирование | Бюджет | Групп с промахами |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for r in best:
        groups[r["gold_norm_id"]].append(r)
    for norm, rr in sorted(groups.items(), key=lambda item: -sum(not r["budget_hit"] for r in item[1]))[:10]:
        losses = Counter(r["first_loss"] for r in rr)
        lines.append(f"| {norm.split(':', 2)[2]} | {len(rr)} | {losses['found']} | "
                     f"{losses['article_miss']} | {losses['chunk_top20_miss']} | {losses['budget_miss']} | "
                     f"{len({r['case_group_id'] for r in rr if not r['budget_hit']})} |")
    lines += ["", "## Механизмы ошибок и следующий эксперимент", "",
              "Две короткие нормы ст. 42 ч. 2 (п. 1 и п. 4) дают 31 из 57 промахов "
              "ранжирования в этом варианте. Их тексты описывают роль документа, тогда как "
              "довод и claim содержат подробности оборудования, опыта или качества товара. "
              "У п. 4 промахи охватывают 7 групп: 12 вхождений нельзя считать 12 независимыми темами.", "",
              "В просмотренных промахах п. 4 довод прямо содержит формулировки «критерии оценки» "
              "и описание неопределённости, но выдачу занимают нормы описания объекта закупки. "
              "В примере п. 1 локальный dense-ранг равен 1, BM25 — 27, RRF — 7, "
              "глобальный RRF — 35. Значит увеличение окна само по себе не устраняет "
              "смешение тем и потерю сильного сигнала при RRF.", "",
              "Ст. 7 ч. 3 имеет локальный ранг ≤3 во всех семи промахах при найденной "
              "top-10 статье, но не проходит глобальный top-20. При top-5 шесть из девяти "
              "вхождений уже потеряны на статье. Поэтому нужен отдельно проверяемый "
              "добор из статей 6–10, а не безусловный отказ от них.", "",
              "1. Сохранить полный довод + claim как один канал. Добавить независимые "
              "каналы: claim и дословные абзацы довода, сгруппированные вокруг отдельных "
              "возражений. Все абзацы должны оставаться доступными. Ранжировать по каждому "
              "каналу отдельно и объединять на уровне norm_id. Это проверит потерю фокуса "
              "без переписывания текста и без знания gold.", "",
              "2. Для каждой нормы создать поисковое представление: заголовок статьи, "
              "вводная часть родителя, роль нормы и собственный текст; для явной отсылки — "
              "также связанная норма. Хранить отдельно точную цитату. Проверять весь корпус, "
              "без приставок только к частым gold-ID. Для п. 4 роль документа «порядок оценки "
              "заявок» должна сопоставляться с возражением к критериям, для п. 1 — обязанность "
              "разместить описание объекта и связь со ст. 33.", "",
              "3. Объединять норму и её окна до глобального отбора. Сохранять локальный "
              "ранг и ранг статьи; отдельно проверить резерв сильных dense-кандидатов. "
              "Длина и уровень — признаки, но не безусловный приоритет: повышение длинных "
              "родителей может улучшить ID-попадание без точной цитаты.", "",
              "4. После этих абляций проверить ограниченный добор из статей 6–10. "
              "Сначала проверять каждый механизм отдельно при прежнем бюджете 20/3000; "
              "сообщать парные выигрыши/потери, строгий ID, покрытие текста по исправленным "
              "координатам и результаты по группам. Увеличение бюджета отложить: сейчас "
              "только 4 из 81 оставшихся промахов непосредственно вызваны упаковкой.", "",
              "## Что учитывать из прежних экспериментов", "",
              "На старых усечённых входах простое разделение на довод/claim и равновесный "
              "RRF трёх видов не улучшили иерархию: baseline 77/164, claim-only 58/164, "
              "fusion обоих уровней 73/164 (parent_child_query_views_dev_gold_v2.md). "
              "Поэтому новая гипотеза — выделение конкретных возражений из полного длинного "
              "довода; claim-only остаётся контролем, а не ожидаемым победителем.", "",
              "Приставка с заголовком и отсылкой раньше снизила 77 до 74/164; добавление "
              "содержательного правила связанной статьи дало 80/164 и одновременно увеличило "
              "попадания других отсылочных пунктов в бюджет с 1 до 29 кейсов "
              "(short_reference_prefix_dev_gold_v2.md). Поэтому простое расширение всех "
              "текстов ссылками не следует принимать без проверки вытеснений. Роль документа "
              "лучше проверять как отдельный сигнал соответствия возражению.", "",
              "Выбор ровно одного ID на родительскую часть ранее терял соседние нужные "
              "пункты (norm_selector_dev_gold_v2.md). Дедупликация окон одного norm_id "
              "сохраняет разные пункты и не вводит этого ограничения.", "",
              "## Воспроизведение", "",
              "`.venv/bin/python -m scripts.analyze_norm_search_priorities_v3`", "",
              "SHA-256 проверенных входов и trace:", ""]
    lines.extend(f"- `{k}`: `{v}`" for k, v in hashes.items())
    output = current.ROOT / "evals/reports/norm_search_priorities_v3.md"
    output.write_text("\n".join(lines) + "\n")
    print(output)


if __name__ == "__main__":
    main()
