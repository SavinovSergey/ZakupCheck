"""The chunk-size sensitivity pack can refill after an oversized candidate."""

from types import SimpleNamespace

from scripts.eval_chunk_size_dev import backfill_pack


def test_backfill_skips_oversized_chunk_and_uses_later_evidence() -> None:
    chunks = [SimpleNamespace(text="a" * 3000), SimpleNamespace(text="b" * 9000),
              SimpleNamespace(text="c" * 3)]
    assert backfill_pack(chunks) == [chunks[0], chunks[2]]
