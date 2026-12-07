"""Replay historical norm experiments with macro unique-norm ranking metrics.

No model calls, no gold-dependent ranking, no holdout. Saved packs are immutable.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
from scripts import eval_norm_candidate_pools_v7 as v7
from index.dense import cache_paths

e, v6, b5 = v7.e, v7.v6, v7.v6.b5
KS = (1, 3, 5, 10, 20)
OUT = e.inputs.ANALYSIS / 'norm_ranking_metrics'
REPORT = e.inputs.ROOT / 'evals/reports/norm_ranking_metrics.md'


def unique_norms(chunk_order, chunks):
    # Ties within a physical chunk are broken by ID, never by gold relevance.
    return list(dict.fromkeys(n for i in chunk_order for n in sorted(chunks[i].norm_ids)))


def ranking_metrics(order, golds, units):
    if len(order) != len(set(order)):
        raise ValueError('norm ranking must be unique')
    ids = {g.norm_id for g in golds}
    if not ids or len(ids) != len(golds):
        raise ValueError('empty or duplicate gold')
    result = {}
    for k in KS:
        prefix = order[:k]
        strict = ids.intersection(prefix)
        hierarchy = {g.norm_id for g in golds if any(
            e.norm.is_match(g, SimpleNamespace(norm_ids=[nid]), units) for nid in prefix)}
        ideal = sum(1 / math.log2(r + 2) for r in range(min(k, len(ids))))
        dcg = sum(1 / math.log2(r + 2) for r, nid in enumerate(prefix) if nid in ids)
        result[str(k)] = dict(hit=float(bool(strict)), recall=len(strict)/len(ids),
                             ndcg=dcg/ideal, hierarchy_hit=float(bool(hierarchy)),
                             hierarchy_recall=len(hierarchy)/len(ids))
    return result


def context_metrics(selected, chunks, golds, units):
    packed = [chunks[i] for i in selected]
    strict = sum(any(g.norm_id in c.norm_ids for c in packed) for g in golds)
    hits = sum(any(e.norm.is_match(g, c, units) for c in packed) for g in golds)
    return dict(gold=len(golds), strict_found=strict, hierarchy_found=hits,
                strict_recall=strict/len(golds), hierarchy_recall=hits/len(golds),
                strict_all=float(strict == len(golds)), hierarchy_all=float(hits == len(golds)),
                coverage=statistics.mean(e.norm.covered_fraction(packed, (g.char_start, g.char_end)) for g in golds))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['method']].append(r)
    result = {}
    for method, rr in sorted(groups.items()):
        assert len(rr) == 129 and len({r['case_id'] for r in rr}) == 129
        result[method] = {
            'ranking': {str(k): {key: statistics.mean(r['ranking'][str(k)][key] for r in rr)
                                  for key in rr[0]['ranking'][str(k)]} for k in KS},
            'context': {key: (sum(r['context'][key] for r in rr) if key in
                         ('gold', 'strict_found', 'hierarchy_found') else
                         statistics.mean(r['context'][key] for r in rr)) for key in rr[0]['context']}}
    return result


def write_report(summary, path):
    lines = ['# Пересчёт значимых подходов поиска норм: Hit, Recall, NDCG', '',
        '129 all-specific dev-кейсов, 164 уникальные пары case_id–gold norm_id; m700, dense 8192. '
        'Все метрики @K — macro: одинаковый вес каждого кейса. Holdout не используется.', '',
        '## Протокол', '',
        '- Основные Hit/Recall/NDCG используют точные gold-ID. Бинарная релевантность; '
        'IDCG рассчитан по всем gold-нормам кейса, включая отсутствующие в найденных статьях.',
        '- Рейтинг перед упаковкой преобразован в уникальные norm_id по первому появлению. '
        'Несколько ID одного чанка упорядочены лексикографически, без gold. Повторные окна не дают повторного выигрыша.',
        '- Отдельные hierarchy Hit/Recall допускают дочерний пункт для gold-части; '
        'каждая gold-норма засчитывается максимум один раз. Иерархический NDCG не смешивается со строгим.',
        '- @K измеряет очередь доступных кандидатов перед бюджетом. Для length-вариантов '
        'восстановлен порядок со штрафом; для knapsack показан входной RRF-порядок: оптимизатор выбирает множество, '
        'но не создаёт самостоятельного рейтинга до упаковки. Поэтому одинаковые @K могут давать разный контекст.',
        '- Старые v4 сохраняют первые 20 чанков; проверено, что они содержат не меньше 20 уникальных норм. '
        'Ранние эксперименты на других входах не смешиваются с этим сравнением.',
        '- Контекст берётся из прежних результатов без изменений, максимум 20 чанков /3000 оценочных токенов '
        '(ceil(chars/3)). Покрытие текста считается по исходным координатам; ID-попадание не гарантирует полную цитату.',
        '- stages: все 12 сочетаний выбора окна (all_chunks/BM25/dense/RRF) и глобального BM25/dense/RRF '
        'для top-5 и top-10 статей; v4–v7: все сохранённые варианты соответствующих исследований.', '',
        '## Что изменилось в выводах', '',
        'RRF по нормам (v7/norm_base) улучшает Hit/Recall/NDCG@10 относительно мягкого штрафа '
        '(v5/length_0.25_pool40), хотя в контексте найдено 94 вместо 95 норм по иерархическому критерию. '
        'Это улучшение порядка головы, а не итогового числа покрытых норм.', '',
        'BM25 отдельно имеет максимальный строгий NDCG@10 среди проверенных вариантов, '
        'но уступает norm-RRF по Hit/Recall@10. Значит, BM25 полезен для ранних точных попаданий; '
        'одного NDCG недостаточно для выбора метода.', '',
        'BM25 b=1 с мягким финальным штрафом уступает выбранной базе по @10, но даёт '
        'большее покрытие контекста (97 вместо 95). Union/fragment proposals обычно не меняют '
        'первые 10 позиций: их действие проявляется глубже. База автоматически не заменяется; '
        'различия описательные, без утверждения статистической значимости.', '',
        '## Основные сравнения @10', '',
        '| Метод | Hit@10 | Recall@10 | NDCG@10 | Hier Recall@10 | Recall контекста strict / hier | Все нормы контекста hier | Найдено hier |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    main = ['stages/a5/all_chunks/bm25', 'stages/a5/all_chunks/dense', 'stages/a5/all_chunks/rrf',
            'stages/a5/bm25/bm25', 'stages/a5/bm25/dense',
            'v4/baseline_top10', 'v4/baseline', 'v4/fragments', 'v4/context', 'v4/dense_reserve',
            'v5/backfill_pool40', 'v5/length_0.25_pool40', 'v5/length_0.5_pool40',
            'v5/knapsack_head0_pool40', 'v6/b1_final0.25', 'v6/log05_final0.25',
            'v6/article_setting_final0.25', 'v7/chunk_union', 'v7/norm_base', 'v7/chunk_fragments',
            'v7/norm_combined', 'v7/b1_union']
    for name in main:
        s = summary[name]; r = s['ranking']['10']; c = s['context']
        lines.append(f"| {name} | {r['hit']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} | "
                     f"{r['hierarchy_recall']:.4f} | {c['strict_recall']:.4f} / {c['hierarchy_recall']:.4f} | "
                     f"{c['hierarchy_all']:.4f} | {c['hierarchy_found']}/164 |")
    lines += ['', '## Все варианты и глубины', '']
    for k in KS:
        lines += [f'### K={k}', '', '| Метод | Hit | Recall | NDCG | Hier Hit | Hier Recall |',
                  '|---|---:|---:|---:|---:|---:|']
        for name, s in summary.items():
            r = s['ranking'][str(k)]
            lines.append('| '+name+' | '+' | '.join(f'{r[key]:.4f}' for key in
                         ('hit', 'recall', 'ndcg', 'hierarchy_hit', 'hierarchy_recall'))+' |')
    lines += ['', '## Итоговый контекст', '',
              '| Метод | Strict найдено | Hier найдено | Recall strict | Recall hier | Все strict | Все hier | Покрытие текста |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, s in summary.items():
        c=s['context']
        lines.append(f"| {name} | {c['strict_found']} | {c['hierarchy_found']} | "+' | '.join(
            f'{c[key]:.4f}' for key in ('strict_recall','hierarchy_recall','strict_all','hierarchy_all','coverage'))+' |')
    lines += ['', '## Воспроизведение', '', '```bash',
              'OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.eval_norm_ranking_metrics',
              '.venv/bin/python -m scripts.eval_norm_ranking_metrics --report-only', '```', '',
              'В data/analysis/norm_ranking_metrics/: cases.jsonl с рейтингами и покейсовыми метриками, '
              'summary.json, manifest.json с хешами входов, кешей, исходных trace и кода. '
              'Повторный запуск проверяет прежние контексты и основные контрольные результаты; модель не вызывается.', '']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines))


def main():
    queries, cases, article_rankings, chunks, units, hashes = e.inputs.load_inputs()
    tracked = {}
    def track(path):
        tracked[str(path.relative_to(e.inputs.ROOT))] = e.norm.sha256(path)
        return path
    metas, packs = {}, {}
    for family, directory in [('v5', b5.OUT), ('v6', v6.OUT), ('v7', v7.OUT)]:
        meta = json.loads(track(directory/'meta.json').read_text())
        assert meta['inputs'] == hashes
        path = track(directory/'packs.jsonl')
        assert e.norm.sha256(path) == (meta.get('packs_sha256') or meta['trace_sha256']['packs'])
        metas[family] = meta
        packs[family] = defaultdict(list)
        for r in e.norm.read_jsonl(path):
            packs[family][r['case_id']].append(r)
    m4 = json.loads(track(e.DIR/'results.meta.json').read_text())
    assert all(m4['manifest']['inputs'][k] == val for k, val in hashes.items())
    raw_path, _ = cache_paths(e.inputs.CACHE, e.DENSE_MODEL, 700)
    assert e.norm.sha256(track(raw_path)) == metas['v5']['raw_vectors_sha256']
    raw = e.normalize(np.load(raw_path, allow_pickle=False))
    docs = [e.tokenize(c.text) or ['_empty'] for c in chunks]
    lengths = [len(d) for d in docs]; average = statistics.mean(lengths)
    indexes = {b: e.BM25Okapi(docs, k1=1.5, b=b, epsilon=.25) for b in (.75, 1.)}
    by_article = defaultdict(list)
    for i,c in enumerate(chunks):
        for a in {e.article_key(n) for n in c.norm_ids}: by_article[a].append(i)
    chunk_map = {c.chunk_id:i for i,c in enumerate(chunks)}
    costs = {i:max(1,math.ceil(len(c.text)/3)) for i,c in enumerate(chunks)}
    primary = {cid for cid,c in cases.items() if e.norm.gold_cohort(e.norm.resolved_gold_units(c,units))=='all_specific'}
    assert len(primary)==129
    queries = {q['case_id']:q for q in queries}
    for family, data in packs.items():
        assert set(data)==primary
        expected = set(metas[family]['summary'])
        for rr in data.values():
            assert len(rr)==len(expected) and {r['method'] for r in rr}==expected
    rows=[]
    for num,cid in enumerate(sorted(primary),1):
        path=track(e.DIR/f'case_{cid}.json')
        assert e.norm.sha256(path)==m4['case_sha256'][path.name]
        saved=json.loads(path.read_text()); vectors=[]
        for text in saved['query_views']['full']:
            vp=track(e.DIR/'embeddings'/(e.digest([m4['manifest']['inputs']['model'],8192,e.DENSE_QUERY_PREFIX,text])+'.npy'))
            assert e.norm.sha256(vp)==metas['v5']['query_vectors_sha256'][vp.name]
            vectors.append(np.load(vp,allow_pickle=False))
        dense=(raw@e.normalize(np.stack(vectors)).T).max(axis=1)
        lex={b:index.get_scores(e.tokenize(queries[cid]['blind_query'])) for b,index in indexes.items()}
        variants={}
        for count in (5,10):
            articles=article_rankings[cid][:count]
            indices=sorted({i for a in articles for i in by_article[a]})
            stages,_=e.stage_rankings(chunks,indices,articles,by_article,lex[.75],dense)
            for (local,global_),order in stages.items():
                selected=[chunk_map[c.chunk_id] for c in e.norm.budget_pack([chunks[i] for i in order])]
                variants[f'stages/a{count}/{local}/{global_}']=(order,selected)
        for r in saved['case_results']:
            order=[chunk_map[x] for x in r['top20']]
            assert len(unique_norms(order,chunks))>=20
            variants['v4/'+r['method']]=(order,[chunk_map[x] for x in r['packed']])
        articles=article_rankings[cid][:5]
        indices=sorted({i for a in articles for i in by_article[a]})
        reps=v7.representatives(chunks,indices,lex[.75],articles)
        def scores(lexical):
            return v7.rrf_scores([e.norm.ranked_indices(v,indices) for v in (dense,lexical)])
        raw_scores=scores(lex[.75]); b1_scores=scores(lex[1.])
        norm_scores,_=v7.norm_scores(chunks,indices,dense,lex[.75],reps)
        for family in ('v5','v6','v7'):
            for r in packs[family][cid]:
                method=r['method']; pool=[chunk_map[x] for x in r['pool']]
                selected=[chunk_map[x] for x in r['selected']]
                assert len(pool)==len(set(pool)) and len(selected)==len(set(selected))<=20
                assert set(selected)<=set(pool) and sum(costs[i] for i in selected)<=3000
                order=pool; utility=raw_scores; alpha=0.
                if family=='v5':
                    if method.startswith('length_'): alpha=float(method.split('_')[1])
                elif family=='v6':
                    config='raw' if method=='baseline' else method.rsplit('_final',1)[0]
                    b,kind,threshold,strength=v6.CONFIGS[config]
                    utility=scores(v6.penalize(lex[b],lengths,average,kind,threshold,strength))
                    alpha=.25 if method=='baseline' else float(method.rsplit('_final',1)[1])
                else:
                    utility=norm_scores if method.startswith('norm_') else b1_scores if method.startswith('b1_') else raw_scores
                    alpha=.25
                if alpha: order=sorted(pool,key=lambda i:(-utility[i]/costs[i]**alpha,i))
                if family!='v5' or method not in ('safe_dense_fill',) and not method.startswith('knapsack_'):
                    assert b5.greedy(order,costs)==selected,(cid,family,method)
                variants[family+'/'+method]=(order,selected)
        golds=e.norm.resolved_gold_units(cases[cid],units)
        for method,(order,selected) in variants.items():
            norm_order=unique_norms(order,chunks)
            context=context_metrics(selected,chunks,golds,units)
            if method.startswith('v4/'):
                previous=[r for r in saved['rows'] if r['method']==method.split('/',1)[1]]
                assert len(previous)==len(golds)
                assert context['hierarchy_found']==sum(r['budget_hit'] for r in previous)
                assert context['strict_found']==sum(r['strict_budget_hit'] for r in previous)
                assert math.isclose(context['coverage'], statistics.mean(r['span_coverage_budget'] for r in previous))
            rows.append(dict(case_id=cid,method=method,norm_order=norm_order,
                             selected=[chunks[i].chunk_id for i in selected],
                             ranking=ranking_metrics(norm_order,golds,units),
                             context=context))
        if num%30==0: print(f'evaluated {num}/129',flush=True)
    summary=summarize(rows)
    for family,meta in metas.items():
        for method,prior in meta['summary'].items():
            current=summary[family+'/'+method]['context']
            assert current['hierarchy_found']==prior['norms']
            assert current['strict_found']==prior['strict']
            assert round(current['hierarchy_all']*129)==prior['cases']
    assert summary['v5/length_0.25_pool40']['context']['hierarchy_found']==95
    OUT.mkdir(exist_ok=True)
    (OUT/'cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    code_files=['scripts/eval_norm_ranking_metrics.py','scripts/eval_norm_search_ablation_v4.py',
                'scripts/eval_exact_norm_current_v3.py',
                'scripts/eval_norm_dense_bm25_stages_dev.py','scripts/eval_exact_norm_funnel.py',
                'scripts/eval_norm_budget_v5.py','scripts/eval_norm_bm25_length_v6.py',
                'scripts/eval_norm_candidate_pools_v7.py','scripts/eval_article_length_penalty_dev.py']
    for f in code_files: track(e.inputs.ROOT/f)
    manifest=dict(inputs=hashes,sources=tracked,artifacts={f:e.norm.sha256(OUT/f) for f in ('cases.jsonl','summary.json')},
                  cases=129,gold=164,methods=len(summary),ks=KS)
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    write_report(summary,REPORT)
    print(f'COMPLETE: {len(summary)} methods; {len(rows)} case/method rows')


def replay():
    m=json.loads((OUT/'manifest.json').read_text())
    assert e.inputs.load_inputs()[-1]==m['inputs']
    for name,digest in m['sources'].items(): assert e.norm.sha256(e.inputs.ROOT/name)==digest,name
    for name,digest in m['artifacts'].items(): assert e.norm.sha256(OUT/name)==digest,name
    summary=summarize(list(e.norm.read_jsonl(OUT/'cases.jsonl')))
    assert summary==json.loads((OUT/'summary.json').read_text())
    write_report(summary,REPORT)
    print('VERIFIED_REPORT_REPLAY_OK')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only',action='store_true')
    replay() if parser.parse_args().report_only else main()
