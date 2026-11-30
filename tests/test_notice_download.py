"""Offline checks for notice completeness and redirected EIS notice kinds."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ingest.notices import download as notices


def test_notice_without_documents_page_is_not_complete(tmp_path: Path) -> None:
    out_dir = tmp_path / "0123456789012345678"
    (out_dir / "raw").mkdir(parents=True)
    (out_dir / "text").mkdir()
    (out_dir / "files").mkdir()
    (out_dir / "text/notice_common.txt").write_text("card", encoding="utf-8")
    (out_dir / "files/condition.docx").write_bytes(b"document")
    meta = {
        "documents": [{"status": "downloaded", "path": "files/condition.docx"}],
        "extracted": [{"source": "raw/notice_common.html", "method": "html",
                       "text_path": "text/notice_common.txt"}],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert not notices.notice_complete(out_dir)
    (out_dir / "text/notice_documents.txt").write_text("documents", encoding="utf-8")
    meta["extracted"].append({"source": "raw/notice_documents.html", "method": "html",
                              "text_path": "text/notice_documents.txt"})
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert notices.notice_complete(out_dir)
    meta["extracted"] = meta["extracted"][1:]
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert not notices.notice_complete(out_dir)
    meta["extracted"].insert(0, {"source": "raw/notice_common.html", "method": "html",
                                 "text_path": "text/notice_common.txt"})
    meta["documents"][0]["status"] = "error"
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert not notices.notice_complete(out_dir)
    meta["documents"] = [{"status": "skipped", "title": "conditions.xlsx"}]
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert not notices.notice_complete(out_dir)


def test_common_page_alone_cannot_select_wrong_kind(tmp_path: Path, monkeypatch) -> None:
    number = "0123456789012345678"
    out_dir = tmp_path / number
    (out_dir / "raw").mkdir(parents=True)
    html = "<html>" + number + " ".join(["notice"] * 400) + "</html>"
    (out_dir / "raw/notice_common.html").write_text(html, encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps({
        "card_url": notices.notice_urls(number, "zk20")["common"],
        "documents": [], "extracted": [],
    }), encoding="utf-8")
    calls: list[str] = []

    async def fake_download(url: str, **_kwargs):
        calls.append(url)
        if "/zk20/" not in url:
            raise RuntimeError("wrong kind")
        return html.encode(), "text/html", url

    async def inline_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(notices, "download_url", fake_download)
    monkeypatch.setattr(notices.asyncio, "to_thread", inline_to_thread)
    asyncio.run(notices.fetch_notice_async(number, tmp_path, skip_download=True))
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["notice_kind"] == "zk20"
    assert "/zk20/" in meta["documents_url"]
    assert (out_dir / "raw/notice_documents.html").is_file()
