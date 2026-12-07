"""Gold-free packing and source-preserving quote replacement."""

from types import SimpleNamespace

from scripts import eval_norm_packing_v11 as study


def test_article_penalty_promotes_other_article_and_respects_budget():
    chunks = [SimpleNamespace(norm_ids=["44FZ:art.7:p.1"]),
              SimpleNamespace(norm_ids=["44FZ:art.7:p.2"]),
              SimpleNamespace(norm_ids=["44FZ:art.8:p.1"])]
    scores = {0: 1., 1: .95, 2: .85}
    costs = {0: 1500, 1: 1500, 2: 1500}
    assert study.article_pack([0, 1, 2], scores, costs, chunks) == [0, 1]
    assert study.article_pack([0, 1, 2], scores, costs, chunks, penalty=.25) == [0, 2]
    assert study.article_pack([0, 1, 2], scores, costs, chunks, quota=1) == [0, 2]


def test_shorter_window_preserves_own_norm_source_span():
    nid = "44FZ:art.42:ch.2:p.1"
    chunks = [SimpleNamespace(norm_ids=[nid], char_start=0, char_end=100),
              SimpleNamespace(norm_ids=[nid], char_start=10, char_end=90),
              SimpleNamespace(norm_ids=[nid], char_start=0, char_end=90)]
    units = {nid: SimpleNamespace(char_start=10, char_end=90)}
    pool, scores, swaps = study.shorter_windows([0], {0: .1}, chunks, units,
                                                 {0: 100, 1: 80, 2: 90}, {nid: [0, 1, 2]})
    assert (pool, scores, swaps) == ([1], {1: .1}, 1)


def test_shorter_window_rejects_lost_source_span():
    nid = "44FZ:art.42:ch.2:p.1"
    chunks = [SimpleNamespace(norm_ids=[nid], char_start=0, char_end=100),
              SimpleNamespace(norm_ids=[nid], char_start=20, char_end=80)]
    units = {nid: SimpleNamespace(char_start=10, char_end=90)}
    pool, _, swaps = study.shorter_windows([0], {0: .1}, chunks, units,
                                            {0: 100, 1: 60}, {nid: [0, 1]})
    assert pool == [0] and swaps == 0


def test_structural_parent_penalty_only_after_child():
    point = "44FZ:art.42:ch.2:p.1"
    part = "44FZ:art.42:ch.2"
    other = "44FZ:art.8:ch.1"
    chunks = [SimpleNamespace(norm_ids=[point]), SimpleNamespace(norm_ids=[part]),
              SimpleNamespace(norm_ids=[other])]
    units = {point: SimpleNamespace(level="point", parent_norm_id=part),
             part: SimpleNamespace(level="part", parent_norm_id="44FZ:art.42"),
             other: SimpleNamespace(level="part", parent_norm_id="44FZ:art.8")}
    scores = {0: 1., 1: .95, 2: .85}
    costs = {0: 1500, 1: 1500, 2: 1500}
    assert study.structural_pack([0, 1, 2], scores, costs, chunks, units, 0) == [0, 1]
    assert study.structural_pack([0, 1, 2], scores, costs, chunks, units, .25) == [0, 2]
