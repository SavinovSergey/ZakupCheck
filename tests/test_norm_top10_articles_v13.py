"""Top-10 extensions retain frozen candidates and do not inspect gold."""

from types import SimpleNamespace

from scripts import eval_norm_top10_articles_v13 as study


def test_tail_proposals_limit_each_new_article():
    chunks = [SimpleNamespace(norm_ids=[f"44FZ:art.{a}:ch.1:p.{p}"])
              for a, p in [(1, 1), (6, 1), (6, 2), (6, 3), (7, 1), (7, 2)]]
    scores = {i: .1 + i * .01 for i in range(len(chunks))}
    pool = study.tail_proposals([0], scores, chunks,
                                 ["art.1", "art.2", "art.3", "art.4", "art.5",
                                  "art.6", "art.7"], 2)
    assert pool == [0, 3, 2, 5, 4]


def test_protected_head_precedes_top10_order_and_obeys_budget():
    scores = {0: .1, 1: .9, 2: .8}
    costs = {0: 1000, 1: 1000, 2: 1000}
    order, selected = study.order_pack([0, 1, 2], scores, costs, 2, head=(0,))
    assert order == [0, 1, 2]
    assert selected == [0, 1]


def test_safe_append_preserves_head_and_skips_nonfitting_tail():
    assert study.safe_append([0, 1], [2, 3], {0: 1000, 1: 1500, 2: 600, 3: 400},
                             slots=3) == [0, 1, 3]
