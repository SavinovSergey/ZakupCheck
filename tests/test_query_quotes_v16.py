from copy import deepcopy
from scripts.eval_query_quotes_v16 import quote_view
from scripts.query_relations_v15 import prepare


def test_removes_only_labels_without_mutating_sources_or_main_query():
    source=prepare('Довод участника: __1. Национальный режим.__\nВ извещении не установлены ограничения.\nОспариваемое условие: Цена 100 рублей.')
    saved=deepcopy(source)
    result=quote_view(source)
    assert source==saved
    expected='Исходные фрагменты с контекстом:\n'+'\n'.join(s['clean'] for s in source['features']['evidence'])
    assert result['features']['text']==expected
    assert source['features']['text'].endswith(expected)
    result['features']['text']=source['features']['text']
    assert result==source


def test_no_evidence_still_disables_auxiliary_channel():
    source=prepare('Довод участника: Купили десять стульев.\nОспариваемое условие: Цена 100 рублей.')
    assert not quote_view(source)['features']['text']
