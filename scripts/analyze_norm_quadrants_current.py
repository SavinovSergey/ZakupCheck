"""Reclassify frozen dev case–chunk pairs under current v8 and v15 packs.

Uses the earlier quadrant trace only for immutable gold/chunk features. All
selection labels come from current saved packs. Gold-negative is unconfirmed,
not adjudicated irrelevant. No model calls, no holdout, no retrieval changes.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics

from scripts import eval_query_features_v14 as v

ROOT = v.ROOT
OUT = v.e.inputs.ANALYSIS / 'norm_quadrants_current_v18'
REPORT = ROOT / 'evals/reports/norm_quadrants_current_v18.md'
TRACE = v.e.inputs.ANALYSIS / 'norm_quadrants_norm_v7/case_chunks.jsonl.gz'
TRACE_MANIFEST = TRACE.parent / 'manifest.json'
PACK_DIR = v.e.inputs.ANALYSIS / 'query_relations_v15'
METHODS = ('baseline', 'scoped_dense')
BUDGETS = {'20': 'norm_cases.jsonl', '30': 'norm_cases_slots30.jsonl'}


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def median(values):
    return statistics.median(values) if values else None


def norm_short(value):
    return value.split(':art.', 1)[-1]


def main():
    OUT.mkdir(exist_ok=True)
    queries, cases, article_rankings, chunks, units, inputs = v.e.inputs.load_inputs()
    current_manifest = json.loads((PACK_DIR / 'manifest.json').read_text())
    prior_manifest = json.loads(TRACE_MANIFEST.read_text())
    assert inputs == current_manifest['inputs'] == prior_manifest['inputs']
    assert v.e.norm.sha256(TRACE) == prior_manifest['artifacts']['case_chunks.jsonl.gz']
    for name in BUDGETS.values():
        assert v.e.norm.sha256(PACK_DIR/name) == current_manifest['outputs'][name]
    primary = {cid: v.e.norm.resolved_gold_units(case, units) for cid, case in cases.items()
               if v.e.norm.gold_cohort(v.e.norm.resolved_gold_units(case, units)) == 'all_specific'}
    assert len(primary) == 129 and sum(map(len, primary.values())) == 164
    by_chunk = {chunk.chunk_id: chunk for chunk in chunks}
    assert len(by_chunk) == 2102
    packs = {}
    for budget, name in BUDGETS.items():
        rows = list(read_jsonl(PACK_DIR / name))
        for method in METHODS:
            subset = {r['case_id']: r for r in rows if r['method'] == method}
            assert set(subset) == set(primary)
            packs[budget, method] = subset
    # The 30-slot comparison must use identical candidate pools and ranking.
    for method in METHODS:
        for cid in primary:
            a, b = packs['20', method][cid], packs['30', method][cid]
            assert a['pool'] == b['pool'] and a['chunk_order'] == b['chunk_order']
    gold_ids = {cid: {g.norm_id for g in gs} for cid, gs in primary.items()}
    gold_articles = {cid: {v.e.article_key(n) for n in ids} for cid, ids in gold_ids.items()}
    scopes = {key: Counter() for key in packs}
    pool_matrix = {key: Counter() for key in packs}
    article_matrix = {key: Counter() for key in packs}
    pool_hits = {key: defaultdict(set) for key in packs}
    article_hits = {key: defaultdict(set) for key in packs}
    corpus_hits = defaultdict(set)
    chosen = {key: defaultdict(set) for key in packs}
    feature_values = {key: defaultdict(lambda: defaultdict(list)) for key in packs}
    selected_fp_articles = {key: Counter() for key in packs}
    selected_fp_norms = {key: Counter() for key in packs}
    redundant_fn = {key: Counter() for key in packs}
    matched_windows = defaultdict(list)
    seen = Counter()
    for row in (json.loads(line) for line in gzip.open(TRACE, 'rt')):
        cid = row['case_id']
        if cid not in primary:
            continue
        seen[cid] += 1
        chunk_id = row['chunk_id']
        assert chunk_id in by_chunk and row['norm_ids'] == by_chunk[chunk_id].norm_ids
        relevant = bool(row['y_gold_hierarchy'])
        matched = set(row['matched_gold_ids'])
        assert relevant == bool(matched) and matched <= gold_ids[cid]
        if matched:
            corpus_hits[cid].update(matched)
            for norm_id in matched:
                matched_windows[cid, norm_id].append(row['features'])
            if row['in_articles']:
                for key in packs:
                    article_hits[key][cid].update(matched)
        feats = row['features']
        for key, cases_packs in packs.items():
            pack = cases_packs[cid]
            selected = chunk_id in pack['selected']
            pooled = chunk_id in pack['pool']
            assert not selected or pooled
            q = 'TP' if relevant and selected else 'FN' if relevant else 'FP' if selected else 'TN'
            scopes[key][q] += 1
            pool_q = 'TP' if relevant and pooled else 'FN' if relevant else 'FP' if pooled else 'TN'
            pool_matrix[key][pool_q] += 1
            if row['in_articles']:
                article_matrix[key][q] += 1
            if pooled and matched:
                pool_hits[key][cid].update(matched)
            if selected and matched:
                chosen[key][cid].update(matched)
            if selected or (relevant and row['in_articles'] and not selected):
                groups = (['TP'] if relevant and selected else
                          ['FP', 'FP_gold_article' if feats['article'] in gold_articles[cid]
                           else 'FP_other_article'] if selected else
                          ['FN_all', 'FN_already_covered' if matched <= set(pack['found'])
                           else 'FN_uncovered', 'FN_pool' if not pooled else 'FN_context'])
                for group in groups:
                    for field in ('budget_cost', 'argument_token_overlap', 'claim_token_overlap',
                                  'ref_dense_rank', 'ref_local_dense_rank', 'ref_local_bm25_rank',
                                  'ref_local_rrf_rank', 'article_rank'):
                        value = feats.get(field)
                        if value is not None:
                            feature_values[key][group][field].append(value)
                if selected and not relevant:
                    selected_fp_articles[key]['gold_article' if feats['article'] in gold_articles[cid] else 'other_article'] += 1
                    for nid in row['norm_ids']:
                        selected_fp_norms[key][norm_short(nid)] += 1
                if relevant and not selected:
                    redundant_fn[key]['all_gold_windows'] += 1
                    if matched <= set(pack['found']):
                        redundant_fn[key]['already_covered'] += 1
                    else:
                        redundant_fn[key]['uncovered'] += 1
    assert set(seen) == set(primary) and all(n == 2102 for n in seen.values())
    assert all(corpus_hits[cid] == gold_ids[cid] for cid in primary)
    summary = {'input_sha256': inputs,
               'source': {'trace': v.e.norm.sha256(TRACE),
                          **{name: v.e.norm.sha256(PACK_DIR/name) for name in BUDGETS.values()}},
               'cohort': {'cases': len(primary), 'gold_occurrences': sum(map(len, gold_ids.values())),
                          'chunks_per_case': 2102},
               'variants': {}}
    norm_rows = []
    for key, cases_packs in packs.items():
        budget, method = key
        stage = Counter()
        lost_norms = Counter()
        loss_articles = Counter()
        pool_misses = []
        selection_misses = []
        selected_counts = []
        token_costs = []
        stage_groups = defaultdict(set)
        for cid, golds in primary.items():
            pack = cases_packs[cid]
            selected_counts.append(len(pack['selected']))
            token_costs.append(pack['tokens'])
            found = chosen[key][cid]
            assert found == set(pack['found'])
            assert pool_hits[key][cid] == set(pack['pool_found'])
            for g in golds:
                nid = g.norm_id
                reason = ('found' if nid in found else
                          'article_miss' if nid not in article_hits[key][cid] else
                          'pool_miss' if nid not in pool_hits[key][cid] else 'context_miss')
                stage[reason] += 1
                stage_groups[reason].add(cases[cid]['case_group_id'])
                if reason != 'found':
                    lost_norms[norm_short(nid)] += 1
                    loss_articles[v.e.article_key(nid)] += 1
                if reason == 'pool_miss':
                    pool_misses.append((cid, nid))
                elif reason == 'context_miss':
                    selection_misses.append((cid, nid))
                windows = matched_windows[cid, nid]
                norm_rows.append(dict(case_id=cid, case_group_id=cases[cid]['case_group_id'],
                                      method=method, slots=int(budget), norm_id=nid, first_loss=reason,
                                      article_rank=article_rankings[cid].index(v.e.article_key(nid))+1
                                      if v.e.article_key(nid) in article_rankings[cid] else None,
                                      pool_hit=nid in pool_hits[key][cid], context_hit=nid in found,
                                      unique_norm_rank=(pack['norm_order'].index(nid)+1 if nid in pack['norm_order'] else None),
                                      token_cost=pack['tokens'], chunks_selected=len(pack['selected']),
                                      gold_windows=len(windows),
                                      cheapest_gold_window=min(w['budget_cost'] for w in windows),
                                      best_local_dense_rank=min(w['ref_local_dense_rank'] for w in windows
                                                                if w['ref_local_dense_rank'] is not None),
                                      best_local_bm25_rank=min(w['ref_local_bm25_rank'] for w in windows
                                                               if w['ref_local_bm25_rank'] is not None),
                                      best_local_rrf_rank=min(w['ref_local_rrf_rank'] for w in windows
                                                              if w['ref_local_rrf_rank'] is not None)))
        short = method+'_'+budget
        assert stage['found'] == (108 if method == 'baseline' and budget == '20' else
                                  115 if method == 'baseline' else
                                  111 if budget == '20' else 113)
        stats = {group: {field: {'n': len(values), 'median': median(values),
                                 'q1': sorted(values)[len(values)//4] if values else None,
                                 'q3': sorted(values)[3*len(values)//4] if values else None}
                         for field, values in fields.items()}
                 for group, fields in feature_values[key].items()}
        summary['variants'][short] = dict(stage=dict(stage),
            stage_case_groups={k: len(v) for k, v in stage_groups.items()},
            confusion_corpus=dict(scopes[key]), confusion_articles=dict(article_matrix[key]),
            confusion_pool=dict(pool_matrix[key]), selected_fp_articles=dict(selected_fp_articles[key]),
            selected_fp_norms=selected_fp_norms[key].most_common(15),
            redundant_fn=dict(redundant_fn[key]),
            selected_chunks={'mean': statistics.mean(selected_counts), 'median': median(selected_counts),
                             'at_slot_cap': sum(n == int(budget) for n in selected_counts)},
            tokens={'mean': statistics.mean(token_costs), 'median': median(token_costs),
                    'p90': sorted(token_costs)[int(.9*(len(token_costs)-1))]},
            lost_norms=lost_norms.most_common(20), loss_articles=loss_articles.most_common(),
            pool_misses=pool_misses, context_misses=selection_misses,
            features=stats)
    summary['change'] = {}
    for budget in BUDGETS:
        before = packs[budget, 'baseline']
        after = packs[budget, 'scoped_dense']
        gained = [(cid, n) for cid in primary for n in sorted(set(after[cid]['found'])-set(before[cid]['found']))]
        lost = [(cid, n) for cid in primary for n in sorted(set(before[cid]['found'])-set(after[cid]['found']))]
        summary['change'][budget] = {'gained': gained, 'lost': lost,
            'changed_context_cases': sum(before[cid]['selected']!=after[cid]['selected'] for cid in primary)}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (OUT/'norms.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in norm_rows))
    report(summary)
    print(OUT/'summary.json')


def report(s):
    lines=['# Матрица ошибок текущего поиска норм: база и v15', '',
      'Замороженный dev: 129 кейсов, 164 gold-нормы, 2102 чанка m700 на кейс. '
      'Статьи top-5 фиксированы. Сравнение baseline v8 и scoped_dense v15 при 20/30 чанках '
      'и 3000 оценочных токенах. Holdout не используется.', '',
      '## Определения', '',
      'Единица матрицы — пара «кейс–физический чанк». Положительный чанк содержит gold-ID '
      'или дочерний пункт gold-части; для gold-пункта требуется точный ID. TP — такой чанк '
      'выбран; FN — не выбран; FP* — выбранный чанк без подтверждения в gold; TN — остальные. '
      'FP* не означает юридическую нерелевантность: gold не размечает все допустимые цитаты. '
      'Одну норму могут представлять несколько окон, поэтому нормо-уровневые потери считаются отдельно.', '',
      '## Квадранты по всему корпусу', '',
      '| Метод / мест | TP | FP* | FN | TN | FP* из gold-статьи |',
      '|---|---:|---:|---:|---:|---:|']
    for budget in BUDGETS:
        for method in METHODS:
            x=s['variants'][method+'_'+budget]; c=x['confusion_corpus']
            lines.append(f"| {method} / {budget} | {c.get('TP',0)} | {c.get('FP',0)} | {c.get('FN',0)} | {c.get('TN',0)} | {x['selected_fp_articles'].get('gold_article',0)} / {c.get('FP',0)} |")
    lines+=['','Матрица сильно несбалансирована: TN доминирует, accuracy неинформативна. '
            'Матрицы для выбранных статей и пула сохранены в summary.json.', '',
            '## Первая причина потери по gold-нормам', '',
            '| Метод / мест | Найдена | Статья вне top-5 | Нет в пуле | Есть в пуле, нет в контексте |',
            '|---|---:|---:|---:|---:|']
    for budget in BUDGETS:
        for method in METHODS:
            x=s['variants'][method+'_'+budget];a=x['stage']
            lines.append(f"| {method} / {budget} | {a['found']} | {a['article_miss']} | {a['pool_miss']} | {a['context_miss']} |")
    lines+=['','«Нет в пуле» означает, что gold-статья есть в top-5 и структурный чанк '
            'существует, но текущий кандидатный поиск его не взял. '
            'Все gold-нормы имеют представление в корпусе.','',
            '## Повторные окна и чанки без подтверждения в gold','',
            '| Метод / мест | FN окон в выбранных статьях | Уже покрыты другим окном | Непокрыты | FP* в gold-статьях |',
            '|---|---:|---:|---:|---:|']
    for budget in BUDGETS:
        for method in METHODS:
            x=s['variants'][method+'_'+budget]; r=x['redundant_fn']; f=x['selected_fp_articles']
            lines.append(f"| {method} / {budget} | {r['all_gold_windows']} | {r['already_covered']} | {r['uncovered']} | {f['gold_article']} |")
    lines+=['','FN окон не равны числу пропущенных норм. FP* внутри gold-статей могут быть '
            'полезными соседними нормами; по ним нужна ручная проверка прежде, чем вводить штраф.', '',
            '## Описательные признаки чанков в выбранных статьях', '',
            'Медианы по парам кейс–чанк. TP и FP* — выбранные чанки; FN* — '
            'положительные чанки в выбранных статьях, не попавшие в контекст, включая '
            'повторные окна уже найденных норм. Доли overlap рассчитаны прежним '
            'скриптом по исходному доводу и claim, одинаковым для обоих вариантов. '
            'Ранги dense — справочный исходный рейтинг до v15.', '',
            '| Метод / мест | Группа | Стоимость, токены | Перекрытие довода | Перекрытие claim | Ранг dense | Ранг dense внутри статьи |',
            '|---|---|---:|---:|---:|---:|---:|']
    for budget in BUDGETS:
        for method in METHODS:
            x=s['variants'][method+'_'+budget]
            for group in ('TP','FP','FN_all'):
                f=x['features'].get(group,{})
                def med(name):
                    z=f.get(name,{}).get('median')
                    return '—' if z is None else f'{z:.3f}' if 'overlap' in name else f'{z:g}'
                lines.append(f"| {method} / {budget} | {group} | {med('budget_cost')} | {med('argument_token_overlap')} | {med('claim_token_overlap')} | {med('ref_dense_rank')} | {med('ref_local_dense_rank')} |")
    lines+=['','## Концентрация потерь и кандидатов', '',
            '| Метод / мест | Главные статьи с пропусками | Главные пропущенные нормы | Частые FP* нормы | Медиана чанков | Достигнут предел мест | p90 токенов |',
            '|---|---|---|---|---:|---:|---:|']
    for budget in BUDGETS:
        for method in METHODS:
            x=s['variants'][method+'_'+budget]
            fmt=lambda entries: ', '.join(f'{name} ({count})' for name,count in entries[:3])
            lines.append(f"| {method} / {budget} | {fmt(x['loss_articles'])} | "
                         f"{fmt(x['lost_norms'])} | {fmt(x['selected_fp_norms'])} | "
                         f"{x['selected_chunks']['median']} | "
                         f"{x['selected_chunks']['at_slot_cap']}/129 | {x['tokens']['p90']} |")
    lines+=['','Частые FP* нормы — число выбранных пар «кейс–чанк» без подтверждения в gold; '
            'оно не является числом юридически ошибочных цитат. Полные списки сохранены в summary.json.']
    lines+=['','## Перестановки v15 относительно базы','']
    for budget in BUDGETS:
        d=s['change'][budget]
        lines += [f"- {budget} мест: +{len(d['gained'])}/−{len(d['lost'])} gold-норм, "
                  f"изменён контекст в {d['changed_context_cases']}/129 кейсах. "
                  f"Список приобретений и потерь сохранён в summary.json."]
    notes=ROOT/'evals/reports/norm_quadrants_current_v18_notes.md'
    if notes.exists():lines+=['',notes.read_text()]
    lines+=['','## Воспроизведение','','```bash',
            'OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.analyze_norm_quadrants_current',
            '```','',
            'Артефакты: data/analysis/norm_quadrants_current_v18/summary.json и norms.jsonl. '
            'Входные хеши зафиксированы в summary.json; текущий прогон сверяет их с v15 и прежним '
            'отчётом v7. Gold и признаки прежнего следа неизменны, метки отбора берутся из v15.','']
    REPORT.write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
