"""Controls for structural prefixes and explicit article links."""

from types import SimpleNamespace

from scripts import eval_norm_structure_refs_top10_v9 as study


def unit(nid, article, text, parent=None, level="point", title=None):
    return SimpleNamespace(norm_id=nid, edition_id="x", article=article,
                           parent_norm_id=parent, level=level, text=text, title=title)


def test_parent_prefix_excludes_sibling_text_and_keeps_heading():
    article = unit("44FZ:x:art.42", "42", "Статья 42. Извещение\nмного текста", level="article",
                   title="Извещение")
    parent = unit("44FZ:x:art.42:ch.2", "42", "Извещение содержит документы\nсоседний пункт",
                  "44FZ:x:art.42", level="part")
    child = unit("44FZ:x:art.42:ch.2:p.1", "42", "описание объекта",
                 "44FZ:x:art.42:ch.2")
    units = {u.norm_id: u for u in (article, parent, child)}
    words = study.structural_terms(child, units, set())
    assert {"описание", "объекта", "извещение", "содержит", "документы"} <= words
    assert "соседний" not in words


def test_reference_must_be_explicit_in_own_norm_and_ranked():
    source = unit("44FZ:x:art.42:ch.2:p.1", "42",
                  "описание объекта в соответствии со статьей 33")
    unrelated = unit("44FZ:x:art.42:ch.2:p.2", "42", "обоснование цены")
    assert study.cited_articles(source) == {"art.33"}
    assert study.cited_articles(unrelated) == set()
    score = study.reference_signal({source.norm_id: 0, unrelated.norm_id: 1},
                                   {source.norm_id: source, unrelated.norm_id: unrelated},
                                   ["art.42", "art.33", "art.31"], 3)
    assert score[source.norm_id] > 0
    assert score[unrelated.norm_id] == 0


def test_proposals_exclude_current_pool_and_zero_signal():
    assert study.propose([1], {1: .9, 2: .4, 3: 0, 4: .2}, n=1) == [2]
