"""Protect source coverage and candidate preservation in the dev experiment."""

import re

from scripts.eval_norm_search_ablation_v4 import fragment_spans, insert_reserve, family_merge, structural_text
from schemas.corpus import Chunk, NormUnit


class WordTokenizer:
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}


def test_fragments_cover_the_end_and_middle_of_a_long_argument():
    text = "\n" + ("слово " * 100 + "конец абзаца.\n") * 12 + "Последнее возражение.  "
    spans = fragment_spans(text, WordTokenizer(), max_tokens=96, overlap=12)
    assert len(spans) > 10
    covered = set()
    for left, right in spans:
        covered.update(range(left, right))
    assert covered == set(range(len(text)))
    assert text[spans[-1][0]:spans[-1][1]].endswith("Последнее возражение.  ")


def test_reserve_preserves_head_and_inserts_tail_candidates_once():
    source = list(range(30))
    result, added = insert_reserve(source, [2, 15, 15, 40, 41], 2)
    assert result[:10] == source[:10]
    assert added == [15, 40]
    assert set(result) == set(source) | {40}
    assert len(result) == len(set(result))
    assert source == list(range(30))


def test_repeated_fragments_do_not_multiply_their_vote():
    one = family_merge([0, 1, 2], [[1, 0, 2]], [[2, 1, 0]])
    many = family_merge([0, 1, 2], [[1, 0, 2]], [[2, 1, 0]] * 20)
    assert one == many


def test_context_uses_parent_lead_without_copying_sibling_rules():
    root = "44FZ:test:art.42"
    texts = [(root, "article", None, "Статья 42. Извещение"),
             (root + ":ch.2", "part", root, "2. Извещение содержит документы:\n1) описание;\n2) цена;"),
             (root + ":ch.2:p.1", "point", root + ":ch.2", "1) описание;")]
    units = {i: NormUnit(norm_id=i, edition_id="test", article="42", level=level,
                         parent_norm_id=parent, text=text, char_start=0, char_end=len(text), order=n)
             for n, (i, level, parent, text) in enumerate(texts)}
    chunk = Chunk(chunk_id="test", edition_id="test", chunking="point", norm_ids=[texts[-1][0]],
                  text=texts[-1][-1], char_start=0, char_end=12)
    representation = structural_text(chunk, units)
    assert "Извещение содержит документы:" in representation
    assert chunk.text in representation
    assert "2) цена" not in representation
    assert chunk.text == "1) описание;"
