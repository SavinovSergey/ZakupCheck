"""Citation blocks preserve quote text and enforce both context limits."""

from types import SimpleNamespace

from scripts import eval_norm_evidence_bundles_v12 as study


def chunk(article, point, text, start):
    return SimpleNamespace(norm_ids=[f"44FZ:2026-08-04:art.{article}:ch.1:p.{point}"],
                           text=text, char_start=start)


def test_blocks_keep_source_text_and_norm_labels():
    chunks = [chunk(7, 1, "Первое положение", 100),
              chunk(7, 2, "Второе положение", 200),
              chunk(8, 1, "Другая статья", 300)]
    blocks = study.make_blocks([0, 1, 2], chunks, ["art.7", "art.8"], 700)
    assert len(blocks) == 2
    assert blocks[0]["quote_indices"] == [0, 1]
    assert all(c.text in "\n".join(b["text"] for b in blocks) for c in chunks)
    assert "ch.1 p.2" in blocks[0]["text"]
    assert sum(b["tokens"] for b in blocks) >= sum((len(c.text) + 2) // 3 for c in chunks)
    compact = study.make_blocks([0, 1, 2], chunks, ["art.7", "art.8"], 700,
                                compact=True)
    assert "[ч1п2]" in compact[0]["text"]
    assert sum(b["tokens"] for b in compact) < sum(b["tokens"] for b in blocks)


def test_block_cap_and_total_budget_are_distinct():
    chunks = [chunk(7, 1, "А" * 150, 100),
              chunk(7, 2, "Б" * 150, 300),
              chunk(7, 3, "В" * 150, 500)]
    selected, blocks = study.bundle_pack([0, 1, 2], chunks, ["art.7"],
                                         max_tokens=80, budget=3000, max_blocks=1)
    assert selected == [0] and len(blocks) == 1
    selected, blocks = study.bundle_pack([0, 1, 2], chunks, ["art.7"],
                                         max_tokens=80, budget=3000, max_blocks=2)
    assert selected == [0, 1] and len(blocks) == 2
    selected, blocks = study.bundle_pack([0, 1, 2], chunks, ["art.7"],
                                         max_tokens=700, budget=80, max_blocks=20)
    assert selected == [0] and sum(b["tokens"] for b in blocks) <= 80
