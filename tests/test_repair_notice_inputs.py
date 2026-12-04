from __future__ import annotations

import pytest

from scripts.repair_notice_inputs import write_jsonl


def test_repair_writer_rejects_raw_notice_path(tmp_path) -> None:
    raw_notice = tmp_path / "notice_common.txt"
    raw_notice.write_text("original notice", encoding="utf-8")
    with pytest.raises(ValueError, match="outside analysis ledgers"):
        write_jsonl(raw_notice, [{"case_id": "case"}])
    assert raw_notice.read_text(encoding="utf-8") == "original notice"
