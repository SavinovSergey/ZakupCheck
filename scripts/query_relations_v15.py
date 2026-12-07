"""Source-grounded paragraph/heading relations, not a legal semantic parser.

No gold IDs, case IDs, article mappings, truncation or inferred violations.
"""
import re
from functools import lru_cache
from scripts import query_features_v14 as old
from scripts.query_features_v14 import weighted_bm25

DOCUMENTS = old.DOCUMENTS
OBJECTS = dict(old.OBJECTS, **{
    'требования к участникам': r'требовани\w*(?:[\s,]+\w+){0,3}\s+к\s+участник\w*|квалификаци\w*\s+участник\w*|членств\w*\s+в\s+СРО',
})
ACTIONS = dict(old.DEFECTS, **{
    'оспаривается применение или неприменение': r'неприменени\w*|не\s+примен[яе]\w*|неправомер\w*|необоснован\w*',
})
ANAPHORA = re.compile(r'\b(?:данн\w*|указанн\w*|так\w*)\s+(?:требовани\w*|услови\w*|положени\w*|действи\w*)', re.I)


def allegation_role(text):
    """Conservative textual role heuristic. Keep reasons, never claim semantics."""
    concrete = bool(re.search(
        r'обжалу\w*|в данном случае|в рамках данной закупки|'
        r'заказчик\w*\s+(?:установ\w*|указал\w*|ответил\w*|не\s+(?:установил|указал|применил|разместил)\w*)|'
        r'установлен\w*\s+заказчик\w*|действия заказчика|'
        r'нами\s+не\s+было|на\s+просьбу', text, re.I))
    legal = bool(re.match(r'\s*(?:согласно|в соответствии|в силу|из совокупного толкования)', text, re.I))
    if legal and not concrete:
        return 'general_legal_explanation'
    if re.search(r'контактная информация|номер контактного телефона|почтовый адрес', text, re.I) and not concrete:
        return 'administrative_table'
    if re.match(r'\s*[-*]*\s*если\b', text, re.I) and not concrete:
        return 'conditional_clause_without_allegation'
    cue = concrete or re.search(
        r'заказчик\w*|заявител\w*|\bв\s+(?:извещени\w*|проект\w*\s+контракт\w*|описани\w*\s+объекта)|'
        r'(?:данн\w*|указанн\w*)\s+требовани\w*|неприменени\w*', text, re.I)
    return 'possible_case_allegation' if cue else 'unresolved_role'


def blocks(text):
    # Offset-aligned cleaning keeps exact quotes separately. Single-line headings
    # are kept separate even if no blank line follows them.
    _, _, aligned = old.clean_view(text)
    result = []
    for match in re.finditer(r'\S[^\n]*(?:\n(?!\s*\n)[^\n]+)*', aligned):
        start = match.start()
        for line in match.group().splitlines(keepends=True):
            end = start + len(line.rstrip('\n'))
            raw = aligned[start:end].strip()
            heading = len(raw) <= 240 and bool(re.match(r'(?:#{1,6}\s|\*\*|__|\d+(?:\.\d+)*[.)]\s)', raw))
            if heading or not result or result[-1]['heading'] or result[-1]['end'] < start-1:
                result.append(dict(start=start, end=end, heading=heading))
            else:
                result[-1]['end'] = end
            start += len(line)
    for block in result:
        block['quote'] = text[block['start']:block['end']]
        block['clean'] = old.clean_view(block['quote'])[0]
    return result


def features(argument):
    paragraphs = blocks(argument)
    records, rejected, chosen = [], [], set()
    heading = None
    for i, block in enumerate(paragraphs):
        if block['heading']:
            heading = i  # Every heading ends the previous scope, even without fields.
        text = block['clean']
        actions = old.labels(text, ACTIONS)
        if not actions:
            continue
        role = allegation_role(text)
        if role != 'possible_case_allegation':
            rejected.append(dict(block=i, role=role, quote=block['quote'], start=block['start'], end=block['end']))
            continue
        support = [i]
        if heading is not None and heading != i:
            support.append(heading)
        if i and ANAPHORA.search(text) and not paragraphs[i-1]['heading']:
            # Never cross a heading, and never replace explicit local fields.
            support.append(i-1)
        fields, origins = {}, {}
        for name, patterns in [('documents', DOCUMENTS), ('objects', OBJECTS)]:
            local = old.labels(text, patterns)
            sources = [i] if local else [j for j in support if j != i and old.labels(paragraphs[j]['clean'], patterns)]
            fields[name] = sorted({label for j in sources for label in old.labels(paragraphs[j]['clean'], patterns)})
            origins[name] = [dict(block=j, scope='local' if j == i else 'heading' if j == heading else 'previous_anaphora') for j in sources]
        if not fields['documents'] and not fields['objects']:
            continue
        used = sorted({i, *(x['block'] for values in origins.values() for x in values)})
        chosen.update(used)
        records.append(dict(**fields, actions=actions, action_block=i, origins=origins,
                            support_blocks=used, complete=bool(fields['documents'] and fields['objects']),
                            role=role, status='textual_cooccurrence_or_scope_not_verified_legal_relation'))
    evidence = [dict(block=i, **paragraphs[i]) for i in sorted(chosen)]
    fields = {name: sorted({label for r in records for label in r[name]}) for name in ('documents', 'objects')}
    fields['defects'] = sorted({a for r in records for a in r['actions']})
    lines = []
    for r in records:
        lines.append('Предмет: ' + ('; '.join(r['objects']) or 'не установлен') +
                     '. Документ: ' + ('; '.join(r['documents']) or 'не установлен') +
                     '. Заявленное действие: ' + '; '.join(r['actions']) + '.')
    if evidence:
        lines += ['Исходные фрагменты с контекстом:'] + [p['clean'] for p in evidence]
    return dict(**fields, relations=records, rejected=rejected, evidence=evidence, text='\n'.join(lines))


def prepare(query):
    result = old.prepare(query)
    result['features'] = features(result['argument'])
    return result


@lru_cache(maxsize=8192)
def norm_fields(text):
    return [(set(old.labels(b['clean'], DOCUMENTS)), set(old.labels(b['clean'], OBJECTS))) for b in blocks(text)]


def compatibility(query_features, norm_text):
    # Require both fields in one norm paragraph; absent query fields mean unknown.
    # Actions describe complaints, and are deliberately not matched against law.
    return max((len(set(r['objects']) & obj) / len(r['objects'])
                for r in query_features['relations'] if r['complete']
                for doc, obj in norm_fields(norm_text) if set(r['documents']) & doc), default=0.)
