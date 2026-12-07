"""Protect evidence, offsets and BM25 query-weight semantics."""

import math

import numpy as np
from rank_bm25 import BM25Okapi

from scripts import query_features_v14 as q


def test_cleaning_preserves_registration_dates_negation_and_substantive_contacts():
    text = ('Не допускается РЗН 2020/9632. Дата передачи: 30.12.2026. '
            'Место работ: дом 34/2. Обязательная почта: a@b.ru.\n'
            'ООО «Организация» · example.ru 5 / 12\n'
            'Цена не более 12,5 рублей.')
    clean, edits, _ = q.clean_view(text)
    assert 'РЗН 2020/9632' in clean and '30.12.2026' in clean and 'дом 34/2' in clean
    assert 'не более 12,5' in clean and 'a@b.ru' in clean and 'Не допускается' in clean
    assert 'example.ru' not in clean
    assert len(edits) == 1 and text[edits[0]['start']:edits[0]['end']] == edits[0]['quote']


def test_form_header_requires_both_template_markers():
    head = 'Наименование, фирменное наименование\nООО Заказчик\n'
    boundary = '__Указание на обжалуемые действия заказчика, доводы жалобы.__'
    body = '\n\nВ описании объекта закупки не указаны характеристики.'
    clean, edits, _ = q.clean_view(head + boundary + body)
    assert clean == body.strip()
    assert edits[0]['reason'] == 'complaint_form_header'
    assert not q.clean_view(boundary + body)[1]


def test_grounded_features_preserve_exact_offsets_and_do_not_infer_conflict_pair():
    text = ('Описание объекта закупки: место выполнения работ — город А.\n\n'
            'Проект контракта противоречит закону: не указан срок исполнения.\n\n'
            'С уважением, заявитель.')
    f = q.features(text)
    assert f['evidence'] and 'срок исполнения' in f['objects']
    for item in f['evidence']:
        assert text[item['start']:item['end']] == item['quote']
    assert 'С уважением' not in f['text']
    assert 'заявлено противоречие или различие' in f['defects']
    assert 'confirmed_conflict' not in f


def test_absent_features_are_unknown_and_do_not_boost_candidates():
    f = q.features('Купили десять стульев.')
    assert not f['text'] and not f['evidence']
    assert q.compatibility(f, 'Описание объекта закупки') == 0


def test_software_license_is_not_a_participant_qualification_flag():
    f = q.features('Проект контракта: не указан срок действия лицензии на программное обеспечение.')
    assert 'требования к участникам' not in f['objects']


def test_defect_can_refer_to_subject_in_preceding_paragraph():
    f = q.features('В описании объекта закупки установлено требование.\n\nДанное требование необоснованно.')
    assert len(f['evidence']) == 2
    assert f['documents'] == ['описание объекта закупки']


def test_query_frequency_weights_match_single_term_contributions():
    index = BM25Okapi([['a', 'b'], ['b'], ['c'], ['d']])
    one = index.get_scores(['a'])
    assert np.allclose(q.weighted_bm25(index, 'a a a', 'raw'), 3 * one)
    assert np.allclose(q.weighted_bm25(index, 'a a a', 'binary'), one)
    assert np.allclose(q.weighted_bm25(index, 'a a a', 'log'), (1 + math.log(3)) * one)


def test_prepare_does_not_restore_masked_article_references():
    query = 'Довод участника: Проект контракта не содержит срок исполнения, , .\nОспариваемое условие: Передача 01.01.2027.'
    result = q.prepare(query)
    assert result['argument'] == query.split('\n')[0].removeprefix('Довод участника: ')
    assert '01.01.2027' in result['clean_query']
    assert 'стать' not in result['clean_query']
