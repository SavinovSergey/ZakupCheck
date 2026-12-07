from scripts import query_relations_v15 as q


def test_heading_and_source_offsets():
    text = '__1. Национальный режим.__\nВ извещении не установлены ограничения.\n\n__2. Оплата.__\nВ проекте контракта не указан срок оплаты.'
    f = q.features(text)
    assert f['relations'][0]['objects'] == ['национальный режим']
    assert 'национальный режим' not in f['relations'][-1]['objects']
    for span in f['evidence']:
        assert text[span['start']:span['end']] == span['quote']


def test_unrecognized_heading_ends_topic():
    f = q.features('__Национальный режим__\n\n__Иные вопросы__\n\nВ извещении отсутствует информация.')
    assert not f['relations'][0]['objects']


def test_local_document_overrides_heading():
    f = q.features('__1. Описание объекта закупки.__\n\nВ проекте контракта не указан срок поставки.')
    assert f['relations'][0]['documents'] == ['проект контракта']


def test_anaphora_preserves_previous_subject():
    f = q.features('В извещении указаны требования к участникам.\n\nДанные требования необоснованны.')
    assert f['relations'][0]['complete']
    assert any(o['scope'] == 'previous_anaphora' for o in f['relations'][0]['origins']['objects'])


def test_bonus_requires_joint_fields_and_accepts_intervening_words():
    f = q.features('В извещении отсутствуют требования к участникам.')
    assert q.compatibility(f, 'Извещение содержит требования, предъявляемые к участникам закупки.') == 1
    assert q.compatibility(f, 'Извещение содержит адрес.\n\nТребования к участникам установлены.') == 0
    assert q.compatibility(f, 'Требования к участникам установлены.') == 0


def test_original_input_and_negation_preserved():
    query = 'Довод участника: В извещении не указан срок поставки 30.12.2026.\nОспариваемое условие: Цена 100 рублей.'
    f = q.prepare(query)
    assert f['argument'] in query and f['claim'] in query
    assert 'не указан' in f['features']['text'] and '30.12.2026' in f['features']['text']


def test_legal_condition_and_contact_table_are_not_allegations():
    assert q.allegation_role('Согласно закону заказчик не должен допускать неправомерных действий.') == 'general_legal_explanation'
    assert q.allegation_role('Номер извещения 123. Контактная информация. Факс: информация отсутствует.') == 'administrative_table'
    assert q.allegation_role('*-если оно не содержит недостоверной информации') == 'conditional_clause_without_allegation'
    assert not q.features('В силу закона отсутствие исключений означает запрет.')['relations']


def test_actual_case_can_follow_legal_introduction():
    assert q.allegation_role('В соответствии с законом заявитель обжалует действия заказчика.') == 'possible_case_allegation'
