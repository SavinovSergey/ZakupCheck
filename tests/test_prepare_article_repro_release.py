"""The release candidate contains only the minimum dev fields."""

from __future__ import annotations

import json

from scripts.prepare_article_repro_release import prepare_rows


def test_only_dev_queries_are_exported(tmp_path) -> None:
    source = tmp_path / "queries.jsonl"
    records = [
        {"case_id": f"complaint_{index}", "case_group_id": f"group_{index // 2}",
         "split": "dev", "edition_id": "2026-08-04", "gold_articles": ["42"],
         "blind_query": "blind claim", "raw_query": "raw claim", "source": {"path": "private.txt"}}
        for index in range(139)
    ]
    records.append({**records[0], "case_id": "holdout_secret", "split": "holdout"})
    source.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    result = prepare_rows(source)
    assert len(result) == 139
    assert len({row["case_id"] for row in result}) == 139
    assert {row["split"] for row in result} == {"dev"}
    assert set(result[0]) == {"case_id", "case_group_id", "split", "edition_id",
                              "gold_articles", "blind_query", "raw_query"}
    assert "complaint" not in json.dumps(result)
    assert "private.txt" not in json.dumps(result)
