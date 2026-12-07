import math
from types import SimpleNamespace as NS

import pytest
from scripts.eval_norm_ranking_metrics import ranking_metrics, unique_norms


def unit(nid, level='point', parent=None):
    return NS(norm_id=nid, level=level, parent_norm_id=parent)


def test_unique_norm_ranking_is_gold_blind_and_deduplicates_windows():
    chunks = [NS(norm_ids=['b', 'a']), NS(norm_ids=['a']), NS(norm_ids=['c'])]
    assert unique_norms([0, 1, 2], chunks) == ['a', 'b', 'c']


def test_ndcg_uses_all_gold_including_unretrieved_norms():
    gold = [unit('a'), unit('b')]
    r = ranking_metrics(['noise', 'a'], gold, {g.norm_id:g for g in gold})
    assert r['1']['hit'] == 0
    assert r['3']['hit'] == 1
    assert r['3']['recall'] == .5
    assert r['3']['ndcg'] == pytest.approx((1/math.log2(3))/(1+1/math.log2(3)))


def test_children_cover_parent_once_without_inflating_strict_ndcg():
    parent = unit('part', 'part')
    units = {'part':parent, 'p1':unit('p1', parent='part'), 'p2':unit('p2', parent='part')}
    r = ranking_metrics(['p1', 'p2', 'part'], [parent], units)
    assert r['1']['hierarchy_recall'] == 1
    assert r['1']['recall'] == r['1']['ndcg'] == 0
    assert r['3']['hierarchy_recall'] == 1
    assert r['3']['ndcg'] == .5


def test_part_does_not_cover_point_and_empty_ranking_is_zero():
    point=unit('p', parent='part')
    units={'part':unit('part','part'),'p':point}
    assert ranking_metrics(['part'],[point],units)['1']['hierarchy_hit']==0
    assert all(v==0 for v in ranking_metrics([],[point],units)['20'].values())


def test_duplicate_ranking_or_gold_is_rejected():
    a=unit('a')
    with pytest.raises(ValueError): ranking_metrics(['a','a'],[a],{'a':a})
    with pytest.raises(ValueError): ranking_metrics(['a'],[a,a],{'a':a})
