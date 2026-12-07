from copy import deepcopy
from scripts.eval_query_labels_v17 import transform
from scripts.query_relations_v15 import prepare


def source():
    return prepare('Довод участника: В извещении отсутствуют требования к участникам.\n\nВ извещении заказчик установил неправомерное требование к участникам.\nОспариваемое условие: Цена 100 рублей.')


def test_terms_deduplicates_without_altering_quotes_or_other_fields():
    view=source();old=deepcopy(view);result=transform(view,'terms')
    prefix,tail=result['features']['text'].split('\nИсходные фрагменты с контекстом:\n')
    assert prefix=='требования к участникам; извещение'
    assert tail=='\n'.join(s['clean'] for s in view['features']['evidence'])
    result['features']['text']=view['features']['text']
    assert result==view==old


def test_fields_keeps_repetition_but_removes_action_clause():
    view=source();result=transform(view,'fields')
    prefix,tail=result['features']['text'].split('\nИсходные фрагменты с контекстом:\n')
    expected='Предмет: требования к участникам. Документ: извещение.'
    assert prefix==expected+'\n'+expected
    assert tail=='\n'.join(s['clean'] for s in view['features']['evidence'])
    result['features']['text']=view['features']['text']
    assert result==view


def test_empty_evidence_disables_both_channels():
    view=prepare('Довод участника: Купили десять стульев.\nОспариваемое условие: Цена 100 рублей.')
    for mode in ('terms','fields'):assert transform(view,mode)['features']['text']==''
