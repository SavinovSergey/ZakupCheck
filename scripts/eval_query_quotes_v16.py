"""Ablate only semantic field labels from v15 evidence query, dev only."""
import argparse
from copy import deepcopy
import json
import shutil
from types import SimpleNamespace
from scripts import eval_query_features_v14 as base
from scripts import query_relations_v15 as q

ROOT = base.ROOT
OUT = base.e.inputs.ANALYSIS / 'query_quotes_v16'
PRIOR = base.e.inputs.ANALYSIS / 'query_relations_v15'
REPORT = ROOT / 'evals/reports/query_quotes_v16.md'
METHODS = {'baseline': ('raw', 'raw', 'full', False, False),
           'quote_dense': ('raw', 'raw', 'full', True, False)}
PROTOCOL = dict(base.PROTOCOL, experiment='v16 remove semantic labels only', methods=METHODS,
                features='exact v15 selected clean excerpts, same order and neutral heading; no semantic field labels',
                comparison='v15 scoped_dense; fixed original article top5; .25 additional dense RRF; no pair bonus')


def quote_view(view):
    result = deepcopy(view)
    evidence = result['features']['evidence']
    result['features']['text'] = '\n'.join(['Исходные фрагменты с контекстом:'] + [s['clean'] for s in evidence]) if evidence else ''
    return result


def verify_prior():
    manifest = json.loads((PRIOR/'manifest.json').read_text())
    for name,digest in manifest['outputs'].items():
        assert base.e.norm.sha256(PRIOR/name)==digest,name
    for name in ('scripts/query_relations_v15.py','scripts/query_features_v14.py','scripts/eval_query_features_v14.py'):
        assert base.e.norm.sha256(ROOT/name)==manifest['sources'][name],name
    return manifest


def comparisons():
    _,cases,*_=base.e.inputs.load_inputs()
    result = {}
    for filename in ('norm_cases.jsonl','norm_cases_slots30.jsonl'):
        old = {r['case_id']:r for r in base.e.norm.read_jsonl(PRIOR/filename) if r['method']=='scoped_dense'}
        new = {r['case_id']:r for r in base.e.norm.read_jsonl(OUT/filename) if r['method']=='quote_dense'}
        assert set(old)==set(new) and len(old)==129
        gains, losses = [], []
        for cid in sorted(old):
            gains += [(cid,n) for n in sorted(set(new[cid]['found'])-set(old[cid]['found']))]
            losses += [(cid,n) for n in sorted(set(old[cid]['found'])-set(new[cid]['found']))]
        cis = {}
        for metric in ('hit','recall','ndcg'):
            cis[metric] = base.asdict(base.e.paired_group_bootstrap(
                [old[c]['ranking']['10'][metric] for c in sorted(old)],
                [new[c]['ranking']['10'][metric] for c in sorted(old)],
                [cases[c]['case_group_id'] for c in sorted(old)],samples=2000))
        result[filename] = dict(gains=gains,losses=losses, ranking_delta_ci=cis,
                                changed_orders=sum(old[c]['norm_order']!=new[c]['norm_order'] for c in old),
                                changed_contexts=sum(old[c]['selected']!=new[c]['selected'] for c in old))
    return result


def report():
    verify_prior()
    manifest=json.loads((OUT/'manifest.json').read_text())
    for name,digest in manifest['outputs'].items():
        assert base.e.norm.sha256(OUT/name)==digest,name
    current=json.loads((OUT/'summary.json').read_text())
    previous=json.loads((PRIOR/'summary.json').read_text())
    prior_views={r['case_id']:r for r in base.e.norm.read_jsonl(PRIOR/'input_views.jsonl')}
    views=base.e.norm.read_jsonl(OUT/'input_views.jsonl')
    assert len(views)==len(prior_views)==137
    for view in views:
        expected=quote_view(prior_views[view['case_id']])
        actual=deepcopy(view)
        expected.pop('window_lengths'); actual.pop('window_lengths')
        assert actual==expected,view['case_id']
        before=prior_views[view['case_id']]['features']['text']
        after=view['features']['text']
        assert before.endswith(after) if after else not before
    active=sum(bool(v['features']['text']) for v in views)
    multi=sum(len(v['window_lengths']['evidence'])>1 for v in views)
    prior_multi=sum(len(v['window_lengths']['evidence'])>1 for v in prior_views.values())
    comp=comparisons()
    base.dump(OUT/'comparison.json',comp)
    variants=[('База',current,'baseline'),('Цитаты + подписи (v15)',previous,'scoped_dense'),('Те же цитаты без подписей',current,'quote_dense')]
    lines=['# Цитаты без подписей полей: v16', '',
           '129 dev-кейсов /164 gold-нормы. Отдельно 137 dev-кейсов поиска статей. '
           'Holdout и production не используются, общая база не заменяется.', '',
           '## Контролируемое изменение', '',
           'Удалены только добавленные строки «Предмет… Документ… Заявленное действие…». '
           'Сохранены те же отобранные v15 фрагменты, их порядок, очищенный текст и нейтральный заголовок '
           '«Исходные фрагменты с контекстом:». Исходные заголовки внутри цитат также сохранены. '
           'Состав evidence и весь результат извлечения до удаления подписей проверены на равенство '
           'с сохранённым v15. Полные довод и claim в основном запросе неизменны. '
           'Если фрагментов нет, дополнительный канал отключён в обоих вариантах.', '',
           f'Входы сверены покейсово: дополнительный запрос активен в {active}/137 кейсах. '
           f'Многооконных дополнительных запросов: {prior_multi} с подписями и {multi} без них; '
           'при нулевых значениях различие не объясняется изменением границ окон.', '',
           'Окно 8192 без усечения, дополнительный dense-RRF вес 0.25, фиксированные top-5 статей, '
           'прежние BM25-представители, IDF, штраф стоимости и упаковка 20/30 чанков при 3000 '
           'оценочных токенах ceil(chars/3). Бонус совпадения полей отключён. '
           'Статьи оцениваются отдельно и не меняют вход поиска норм.', '',
           '## Нормы', '',
           'Строгие macro Hit/Recall/NDCG@10 по уникальным norm_id до упаковки. '
           'Контекст hier допускает дочерний пункт для gold-части; strict требует точный ID.', '',
           '| Вариант | Hit@10 | Recall@10 | NDCG@10 | Контекст20 hier/strict | Контекст30 hier/strict | Все нормы20 | Текст20 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,s,m in variants:
        n=s['norms'][m]; r=n['ranking']['10']; c=n['context']; c30=s['norms_slots30'][m]['context']
        lines.append(f"| {label} | {r['hit']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} | {c['hierarchy_found']}/{c['strict_found']} | {c30['hierarchy_found']}/{c30['strict_found']} | {round(c['hierarchy_all']*129)}/129 | {c['coverage']:.4f} |")
    lines += ['', '## Изменения относительно v15 с подписями', '']
    for filename,delta in comp.items():
        lines += [f"- {filename}: +{len(delta['gains'])}/−{len(delta['losses'])}; изменено порядков {delta['changed_orders']}, контекстов {delta['changed_contexts']}.",
                  f"  Приобретены: {delta['gains']}; потеряны: {delta['losses']}."]
    lines += ['', 'Парный групповой bootstrap изменения строгих macro-метрик@10 (описательный, 2000 повторов):', '',
              '```json',json.dumps(comp['norm_cases.jsonl']['ranking_delta_ci'],ensure_ascii=False,indent=2),'```','',
              '## Статьи — отдельный контроль', '', '| Вариант | Hit@5 | Recall@5 | NDCG@5 | Recall@10 |', '|---|---:|---:|---:|---:|']
    for label,s,m in variants:
        r=s['articles'][m]['5']; r10=s['articles'][m]['10']
        lines.append(f"| {label} | {round(r['hit']*137)}/137 | {r['recall']:.4f} | {r['ndcg']:.4f} | {r10['recall']:.4f} |")
    notes=ROOT/'evals/reports/query_quotes_v16_notes.md'
    if notes.exists():lines += ['',notes.read_text()]
    lines += ['', '## Воспроизведение', '', '```bash',
              'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.eval_query_quotes_v16',
              '.venv/bin/python -m scripts.eval_query_quotes_v16 --report-only','```','',
              'Полные запросы и покейсовые результаты: data/analysis/query_quotes_v16/. '
              'Хеши кода, входов, векторов и результатов записаны в manifest.json. '
              'Dev многократно использован для исследований; интервалы не доказывают обобщение. '
              'Извлечение цитат сохраняет известные ошибки v15: этот опыт проверяет подписи, а не исправляет извлекатель.', '']
    REPORT.write_text('\n'.join(lines))


def main():
    manifest=verify_prior()
    OUT.mkdir(exist_ok=True)
    (OUT/'embeddings').mkdir(exist_ok=True)
    frozen={(r['argument'],r['claim']):r for r in base.e.norm.read_jsonl(PRIOR/'extraction.jsonl')}
    def prepare(query):
        view=q.prepare(query)
        saved=frozen[view['argument'],view['claim']]
        assert view['features']==saved['features']
        return quote_view(view)
    for name,digest in manifest['sources'].items():
        source=ROOT/name
        if source.parent==PRIOR/'embeddings':
            assert base.e.norm.sha256(source)==digest
            target=OUT/'embeddings'/source.name
            if not target.exists():shutil.copyfile(source,target)
    base.OUT,base.REPORT,base.METHODS,base.PROTOCOL=OUT,REPORT,METHODS,PROTOCOL
    base.qf=SimpleNamespace(prepare=prepare,weighted_bm25=q.weighted_bm25,compatibility=q.compatibility)
    base.report=report
    base.main()
    # The unchanged base must agree case-by-case with v15, including ranks.
    for filename in ('norm_cases.jsonl','norm_cases_slots30.jsonl','article_cases.jsonl'):
        old=[r for r in base.e.norm.read_jsonl(PRIOR/filename) if r['method']=='baseline']
        new=[r for r in base.e.norm.read_jsonl(OUT/filename) if r['method']=='baseline']
        assert old==new,filename
    result=json.loads((OUT/'manifest.json').read_text())
    sources=[ROOT/'scripts/eval_query_quotes_v16.py',ROOT/'scripts/query_relations_v15.py',PRIOR/'manifest.json',PRIOR/'extraction.jsonl',PRIOR/'summary.json',PRIOR/'norm_cases.jsonl',PRIOR/'norm_cases_slots30.jsonl',PRIOR/'article_cases.jsonl']
    notes=ROOT/'evals/reports/query_quotes_v16_notes.md'
    if notes.exists():sources.append(notes)
    for path in sources:result['sources'][str(path.relative_to(ROOT))]=base.e.norm.sha256(path)
    result['outputs']['comparison.json']=base.e.norm.sha256(OUT/'comparison.json')
    base.dump(OUT/'manifest.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    report() if args.report_only else main()
