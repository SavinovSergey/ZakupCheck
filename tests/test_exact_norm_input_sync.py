"""Current gold joins and raw source offsets preserve the audited labels."""

from __future__ import annotations

from scripts.align_m700_source_offsets import align
from scripts.sync_exact_norm_inputs import build


def test_current_gold_updates_queries_without_changing_audited_target(monkeypatch) -> None:
    import scripts.sync_exact_norm_inputs as sync

    def fake_build(cases, annotations, units):
        audited = []
        for case in cases:
            if case["split"] == "dev" and case["case_id"] not in {"c137", "c138"}:
                updated = dict(case)
                updated["target"] = {"gold_articles": ["42"], "gold_norms": [{"norm_id": "norm"}]}
                audited.append(updated)
        return audited, {"labels": 137, "changed_cases": 1,
                         "excluded_ids": ["c137", "c138"]}

    monkeypatch.setattr(sync.gold, "build", fake_build)
    cases = [{"case_id": f"c{i}", "split": "dev" if i < 139 else "holdout",
              "case_group_id": f"g{i}", "target": {"gold_articles": ["33"]},
              "input": {"claim": "new"}} for i in range(189)]
    queries = [{"case_id": c["case_id"], "split": c["split"],
                "case_group_id": c["case_group_id"], "gold_articles": ["33"],
                "blind_query": "current query", "raw_query": "current raw"} for c in cases]
    historical = [{**c, "target": {"gold_articles": ["42"],
                                  "gold_norms": [{"norm_id": "norm"}]},
                   "input": {"claim": "old"}} for c in cases
                  if c["split"] == "dev" and c["case_id"] not in {"c137", "c138"}]
    current, selected, meta = build(cases, queries, [], set(), historical)
    assert len(current) == len(selected) == 137
    assert all(q["gold_articles"] == ["42"] and q["blind_query"] == "current query"
               for q in selected)
    assert len(meta["changed_input_ids_since_v2"]) == 137
    assert meta["holdout_written"] == 0


def test_window_offsets_map_to_raw_source() -> None:
    raw = "A\n\nB C"
    unit = {"norm_id": "n", "text": "A\nB C", "char_start": 0, "char_end": len(raw)}
    chunk = {"chunk_id": "c", "chunking": "window", "norm_ids": ["n"],
             "char_start": 2, "char_end": 5, "text": "B C"}
    aligned, meta = align([chunk], [unit], raw)
    assert aligned[0]["char_start"] == 3
    assert aligned[0]["char_end"] == 6
    assert aligned[0]["text"] == chunk["text"]
    assert meta["windows_with_changed_offset"] == 1
