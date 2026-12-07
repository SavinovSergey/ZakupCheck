"""Frozen v15 excerpts: unique topic words vs object/document labels without action."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from scripts import eval_query_quotes_v16 as runner

ROOT=runner.ROOT
OUT=runner.base.e.inputs.ANALYSIS/'query_labels_v17'
REPORT=ROOT/'evals/reports/query_labels_v17.md'
MODES=('terms','fields')


def transform(view, mode):
    if mode not in MODES:
        raise ValueError(mode)
    result=deepcopy(view)
    f=result['features']
    if not f['evidence']:
        f['text']=''
        return result
    if mode=='terms':
        # Unique values in stable first-occurrence order; no unknown placeholders,
        # field names, action categories, or inferred relation between the words.
        values=list(dict.fromkeys(x for r in f['relations'] for key in ('objects','documents') for x in r[key]))
        prefix=['; '.join(values)] if values else []
    else:
        # Preserve relation order, repetitions, unknowns, and wording of v15.
        # Only the action-category clause is removed.
        prefix=['Предмет: '+('; '.join(r['objects']) or 'не установлен')+
                '. Документ: '+('; '.join(r['documents']) or 'не установлен')+'.'
                for r in f['relations']]
    f['text']='\n'.join(prefix+['Исходные фрагменты с контекстом:']+[s['clean'] for s in f['evidence']])
    return result


def variant_report():
    # The v16 runner expects a saved paired comparison after the evaluation.
    runner.base.dump(runner.OUT/'comparison.json',runner.comparisons())


def run_variant(mode):
    target=OUT/mode
    target.mkdir(parents=True,exist_ok=True)
    runner.OUT=target
    runner.quote_view=lambda view:transform(view,mode)
    runner.report=variant_report
    runner.PROTOCOL=dict(runner.PROTOCOL,experiment='v17 '+mode,
        features=('unique object/document values, first-occurrence order; no action labels' if mode=='terms'
                  else 'v15 repeated object/document fields and unknowns retained; action clause removed'),
        fixed='v15 evidence, quote text/order, original full query, article top5, .25 dense RRF, no pair bonus')
    runner.main()
    manifest=json.loads((target/'manifest.json').read_text())
    manifest['sources']['scripts/eval_query_labels_v17.py']=runner.base.e.norm.sha256(Path(__file__))
    # Verify the counterfactual inputs independently, using saved query views.
    prior={r['case_id']:r for r in runner.base.e.norm.read_jsonl(runner.PRIOR/'input_views.jsonl')}
    views=runner.base.e.norm.read_jsonl(target/'input_views.jsonl')
    assert len(views)==len(prior)==137
    for view in views:
        expected=transform(prior[view['case_id']],mode)
        actual=deepcopy(view)
        expected.pop('window_lengths'); actual.pop('window_lengths')
        assert expected==actual,view['case_id']
    runner.base.dump(target/'manifest.json',manifest)


def report():
    folders=[('База',runner.PRIOR,'baseline'),('Полные подписи v15',runner.PRIOR,'scoped_dense'),
             ('Без подписей v16',runner.base.e.inputs.ANALYSIS/'query_quotes_v16','quote_dense'),
             ('Уникальные темы',OUT/'terms','quote_dense'),('Предмет + документ',OUT/'fields','quote_dense')]
    lines=['# Тематические слова и состав подписей: v17','',
           '129 dev-кейсов /164 gold-нормы; отдельно137 dev-кейсов для контроля статей. '
           'Holdout и production не используются. Общая база не заменяется.','',
           '## Протокол','',
           'Два заранее заданных варианта при тех же цитатах v15:','',
           '- `terms`: уникальные значения предметов и документов в порядке первого появления, '
           'одной строкой через точку с запятой; без названий полей, неизвестных значений и категорий действий.',
           '- `fields`: прежние строки «Предмет… Документ…», с прежними повторениями и неизвестными значениями, '
           'но без «Заявленное действие…».','',
           'Нейтральный заголовок перед цитатами, цитаты, их порядок и очистка, полный основной довод и claim '
           'сохранены. Это проверено покейсовым сравнением всех полей входа, кроме изменённого текста '
           'дополнительного запроса и его токенизации. При отсутствии цитат дополнительный канал отключён.', '',
           'Dense8192 без усечения, дополнительный RRF вес0.25, фиксированные top-5 статей, прежние '
           'BM25-представители, IDF, штраф стоимости, бюджеты20/30 чанков и3000 оценочных токенов ceil(chars/3). '
           'Бонус совпадения полей отключён. Статьи пересчитаны отдельно и не меняют вход поиска норм.', '',
           'Сравнение `fields` с v15 изолирует удаление категории действия. `terms` дополнительно меняет '
           'повторы и синтаксис: его результат нельзя приписать только отсутствию названий полей.', '',
           '## Нормы','',
           'Строгие macro-метрики уникальных norm_id до упаковки. Контекст hier допускает дочерний пункт '
           'для gold-части; strict требует точный ID.','',
           '| Вариант | Hit@10 | Recall@10 | NDCG@10 | Контекст20 hier/strict | Контекст30 hier/strict | Все нормы20 | Текст20 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    summaries={}
    for label,folder,method in folders:
        manifest=json.loads((folder/'manifest.json').read_text())
        for name,digest in manifest['outputs'].items():
            assert runner.base.e.norm.sha256(folder/name)==digest,(folder,name)
        s=json.loads((folder/'summary.json').read_text());summaries[label]=(s,method)
        r=s['norms'][method]['ranking']['10'];c=s['norms'][method]['context'];c30=s['norms_slots30'][method]['context']
        lines.append(f"| {label} | {r['hit']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} | {c['hierarchy_found']}/{c['strict_found']} | {c30['hierarchy_found']}/{c30['strict_found']} | {round(c['hierarchy_all']*129)}/129 | {c['coverage']:.4f} |")
    lines+=['','## Парные изменения относительно полных подписей v15','']
    for mode in MODES:
        comp=json.loads((OUT/mode/'comparison.json').read_text())
        views=runner.base.e.norm.read_jsonl(OUT/mode/'input_views.jsonl')
        lines += [f"### {mode}",'',f"Активный дополнительный запрос: {sum(bool(v['features']['text']) for v in views)}/137; многооконных запросов: {sum(len(v['window_lengths']['evidence'])>1 for v in views)}.",'']
        for filename,d in comp.items():
            lines += [f"- {filename}: +{len(d['gains'])}/−{len(d['losses'])}; приобретены {d['gains']}; потеряны {d['losses']}."]
        lines += ['', 'Парный групповой bootstrap изменения строгих macro-метрик@10 (описательный):','',
                  '```json',json.dumps(comp['norm_cases.jsonl']['ranking_delta_ci'],ensure_ascii=False,indent=2),'```','']
    lines+=['## Статьи: отдельный контроль','','| Вариант | Hit@5 | Recall@5 | NDCG@5 | Recall@10 |','|---|---:|---:|---:|---:|']
    for label,(s,m) in summaries.items():
        r=s['articles'][m]['5'];r10=s['articles'][m]['10']
        lines.append(f"| {label} | {round(r['hit']*137)}/137 | {r['recall']:.4f} | {r['ndcg']:.4f} | {r10['recall']:.4f} |")
    notes=ROOT/'evals/reports/query_labels_v17_notes.md'
    if notes.exists():lines+=['',notes.read_text()]
    lines+=['','## Воспроизведение','','```bash',
            'OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_query_labels_v17.py',
            'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.eval_query_labels_v17',
            '.venv/bin/python -m scripts.eval_query_labels_v17 --report-only','```','',
            'Артефакты каждого варианта: data/analysis/query_labels_v17/{terms,fields}/. '
            'Запуски независимы, baseline сверяется покейсово с v15. Хеши кода, данных, модели, векторов '
            'и результатов сохраняются. Извлекатель и его известные ошибки не исправляются в этом опыте. '
            'Dev многократно использован; интервалы не доказывают обобщение.','']
    REPORT.write_text('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=MODES)
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    if args.variant:run_variant(args.variant)
    elif args.report_only:report()
    else:
        for mode in MODES:
            subprocess.run([sys.executable,'-m','scripts.eval_query_labels_v17','--variant',mode],check=True)
        report()
