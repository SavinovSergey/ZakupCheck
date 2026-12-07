"""Dev-only scoped query relations, using the unchanged v14 evaluation engine."""
import argparse
import json
import random
import shutil
from scripts import eval_query_features_v14 as base
from scripts import query_relations_v15 as q

ROOT = base.ROOT
OUT = base.e.inputs.ANALYSIS / 'query_relations_v15'
REPORT = ROOT / 'evals/reports/query_relations_v15.md'
METHODS = {
    'baseline': ('raw', 'raw', 'full', False, False),
    'scoped_dense': ('raw', 'raw', 'full', True, False),
    'scoped_pair': ('raw', 'raw', 'full', False, True),
    'scoped_combined': ('raw', 'raw', 'full', True, True),
}
PROTOCOL = dict(base.PROTOCOL, experiment='v15 scoped query relations',
                methods=METHODS, dense_weight=.25, pair_bonus=.15,
                features='same-paragraph fields, explicit heading scope, previous paragraph only with anaphora; unknown allowed',
                pair='document and object cooccur in one paragraph of own norm text; no action matching',
                limitations='deterministic scope approximation; does not establish semantic/legal relations; no gold used in features')


def audit():
    OUT.mkdir(exist_ok=True)
    queries, *_ = base.e.inputs.load_inputs()
    rows = [dict(case_id=r['case_id'], **q.prepare(r['blind_query'])) for r in queries]
    for r in rows:
        for span in r['features']['evidence']:
            assert r['argument'][span['start']:span['end']] == span['quote']
    base.dump_rows(OUT / 'extraction.jsonl', rows)
    rng = random.Random(1616)
    eligible = [r for r in rows if r['features']['relations']]
    samples = []
    for r in rng.sample(eligible, min(12, len(eligible))):
        relation = rng.choice(r['features']['relations'])
        samples.append(dict(case_id=r['case_id'], relation=relation,
                            evidence=[s for s in r['features']['evidence'] if s['block'] in relation['support_blocks']]))
    base.dump(OUT / 'audit_sample.json', samples)
    counts = dict(cases=len(rows), with_relations=len(eligible),
                  complete_cases=sum(any(t['complete'] for t in r['features']['relations']) for r in rows),
                  relations=sum(len(r['features']['relations']) for r in rows),
                  source_spans=sum(len(r['features']['evidence']) for r in rows),
                  heading_links=sum(any(o['scope']=='heading' for v in t['origins'].values() for o in v)
                                    for r in rows for t in r['features']['relations']),
                  anaphora_links=sum(any(o['scope']=='previous_anaphora' for v in t['origins'].values() for o in v)
                                    for r in rows for t in r['features']['relations']))
    base.dump(OUT / 'audit_counts.json', counts)
    print(json.dumps(counts), flush=True)


def report():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    for name, digest in manifest['outputs'].items():
        assert base.e.norm.sha256(OUT / name) == digest, name
    summary = json.loads((OUT / 'summary.json').read_text())
    counts = json.loads((OUT / 'audit_counts.json').read_text())
    audit_path = ROOT / 'evals/reports/query_relations_v15_audit.json'
    review = json.loads(audit_path.read_text())
    assert base.e.norm.sha256(OUT / 'audit_sample.json') == review['sample_sha256']
    lines = ['# Связанные поля довода: эксперимент v15', '',
             '129 dev-кейсов /164 gold-нормы. Top-5 статей, полные довод и claim, исходные BM25/dense, '
             'представители цитат и IDF неизменны. Только дополнительное представление и/или мягкий бонус. '
             'Holdout и production не используются. База воспроизводится покейсово.', '',
             '## Протокол', '',
             'Извлечение детерминированное: предмет, документ и заявленный дефект связываются в пределах '
             'абзаца; недостающий предмет/документ может быть взят из явного заголовка или предыдущего '
             'абзаца при указательном выражении. Новый заголовок заканчивает прежнюю область действия. '
             'Явные локальные поля имеют приоритет. Источник каждого поля и исходные цитаты сохраняются. '
             'Это проверка текстовой структуры, а не полноценное понимание юридических отношений.', '',
             'Веса зафиксированы до расчёта: scoped_dense — дополнительный dense-RRF голос 0.25; '
             'scoped_pair — бонус до 15%, только если документ и предмет совпали внутри одного абзаца '
             'самой нормы. Заявленные нарушения не сопоставляются с законом как доказанные факты. '
             'Нет фильтрации кандидатов. scoped_combined объединяет оба сигнала. Окно dense8192, без усечения. '
             'Для статей бонус полей не применяется; их отдельный результат не подаётся в поиск норм.', '',
             '## Проверка извлечения', '', f'Автоматические счётчики: `{counts}`.', '',
             'Цитаты проверены точным срезом исходного текста. Для проверки смысла случайно выбраны '
             '12 кейсов (seed1616), по одной связи; audit_sample.json содержит полные подтверждающие '
             'фрагменты. Полнота извлечения на всех кейсах не размечена, поэтому число извлечённых связей '
             'не является оценкой recall или precision.', '',
             'Перед оценкой retrieval на первичной выборке seed1515 обнаружены цитаты закона и служебные '
             'таблицы, ошибочно принятые за жалобу. По этому аудиту добавлена эвристика роли абзаца. '
             'После этого правила заморожены; независимая от первой процедура выборки seed1616 дала '
             '4 пригодные связи из 12 (из них 2 с неизвестным документом), 8 с неверным предметом, '
             'связью или ролью. Это ручная диагностическая оценка ассистента, не независимая экспертная '
             'разметка. Кейсы внутри выборки могут относиться к одной группе.', '',
             'Подробная разметка: [query_relations_v15_audit.json](query_relations_v15_audit.json). '
             'Точность исходных цитат не означает точности смысловой связи. Например, характеристика '
             'критерия оценки ошибочно отнесена к характеристикам товара; акт приемки прежнего договора '
             'смешан с приемкой текущей закупки; заголовок таблицы распространён на заключение жалобы.', '',
             '## Метрики норм', '',
             'Строгие macro-метрики по уникальным norm_id до упаковки. Контекст — иерархическое / строгое '
             'покрытие из 164 при 3000 оценочных токенах ceil(chars/3).', '',
             '| Метод | Hit@10 | Recall@10 | NDCG@10 | Контекст20 hier/strict | Контекст30 hier/strict | Все нормы20 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in METHODS:
        s=summary['norms'][name]; r=s['ranking']['10']; c=s['context']; c30=summary['norms_slots30'][name]['context']
        lines.append(f"| {name} | {r['hit']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} | {c['hierarchy_found']}/{c['strict_found']} | {c30['hierarchy_found']}/{c30['strict_found']} | {round(c['hierarchy_all']*129)}/129 |")
    lines += ['', '## Перестановки норм', '']
    for name in METHODS:
        s=summary['norms'][name]
        if name != 'baseline':
            lines += [f"- {name}: +{len(s['gains'])}/−{len(s['losses'])}; парный описательный bootstrap изменения macro hierarchy recall контекста: {s['recall_ci']}."]
    lines += ['', '## Статьи — отдельный контроль', '', '| Метод | Hit@5 | Recall@5 | NDCG@5 | Recall@10 |', '|---|---:|---:|---:|---:|']
    for name,s in summary['articles'].items():
        r=s['5']; lines.append(f"| {name} | {r['hit']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} | {s['10']['recall']:.4f} |")
    notes=ROOT/'evals/reports/query_relations_v15_notes.md'
    if notes.exists():
        lines += ['', notes.read_text()]
    lines += ['', '## Воспроизведение', '', '```bash',
              'OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_query_relations_v15.py',
              'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.eval_query_relations_v15',
              '.venv/bin/python -m scripts.eval_query_relations_v15 --report-only', '```', '',
              'Данные: data/analysis/query_relations_v15/. Manifest содержит хеши входов, кода, модели, '
              'векторов и результатов. Это исследование на многократно использованном dev; '
              'малые выигрыши не доказывают обобщение. Скорость не измерялась.', '']
    REPORT.write_text('\n'.join(lines))


def main():
    audit()
    # Copy only verified hash-addressed v14 vectors; never reuse vectors for a
    # changed query. New scoped queries receive their own text-derived cache key.
    prior=base.OUT
    manifest=json.loads((prior/'manifest.json').read_text())
    (OUT/'embeddings').mkdir(exist_ok=True)
    for name,digest in manifest['sources'].items():
        source=ROOT/name
        if source.parent == prior/'embeddings':
            assert base.e.norm.sha256(source)==digest
            target=OUT/'embeddings'/source.name
            if not target.exists():
                shutil.copyfile(source,target)
    base.OUT, base.REPORT, base.METHODS, base.PROTOCOL = OUT, REPORT, METHODS, PROTOCOL
    base.qf, base.report = q, report
    base.main()
    manifest=json.loads((OUT/'manifest.json').read_text())
    for name in ('scripts/query_relations_v15.py', 'scripts/eval_query_relations_v15.py'):
        manifest['sources'][name]=base.e.norm.sha256(ROOT/name)
    for name in ('evals/reports/query_relations_v15_audit.json', 'evals/reports/query_relations_v15_notes.md'):
        if (ROOT/name).exists():
            manifest['sources'][name]=base.e.norm.sha256(ROOT/name)
    for name in ('extraction.jsonl', 'audit_sample.json', 'audit_counts.json'):
        manifest['outputs'][name]=base.e.norm.sha256(OUT/name)
    base.dump(OUT/'manifest.json',manifest)
    report()


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    if args.report_only:
        report()
    elif args.audit_only:
        audit()
    else:
        main()
