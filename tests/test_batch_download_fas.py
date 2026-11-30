"""Тесты batch-оркестратора без сети."""

from __future__ import annotations

import importlib.util
import asyncio
import hashlib
import json
import urllib.error
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "batch_download_fas.py"


def load_batch_module():
    spec = importlib.util.spec_from_file_location("batch_download_fas_under_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_ready_meta(out_dir: Path, number: str) -> None:
    (out_dir / "text").mkdir(parents=True)
    (out_dir / "text" / "card_information.txt").write_text("card\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "complaint_number": number,
                "documents": [],
                "extracted": [
                    {
                        "source": "raw/card_information.html",
                        "text_path": "text/card_information.txt",
                        "method": "html",
                        "chars": 4,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_load_numbers_validates_and_deduplicates(tmp_path: Path) -> None:
    batch = load_batch_module()
    numbers = tmp_path / "numbers.txt"
    numbers.write_text(
        "123456\n"
        "2026001А9274002173\n"
        "2026001G2103000220\n"
        "https://example.test/?complaintNumber=789012\n"
        "123456\n"
        "../escape\n"
        "не номер\n",
        encoding="utf-8",
    )
    assert batch.load_numbers(numbers) == [
        "123456", "2026001А9274002173", "2026001G2103000220", "789012"
    ]


def test_ready_requires_existing_html_text(tmp_path: Path) -> None:
    batch = load_batch_module()
    out_dir = tmp_path / "123"
    out_dir.mkdir()
    (out_dir / "meta.json").write_text(
        json.dumps({"extracted": [{"method": "pending", "source": "scan.pdf"}]}),
        encoding="utf-8",
    )
    assert not batch.complaint_ready(out_dir)
    write_ready_meta(out_dir, "123")
    assert batch.complaint_ready(out_dir)


def test_partial_attachments_are_not_treated_as_ready(tmp_path: Path) -> None:
    batch = load_batch_module()
    out_dir = tmp_path / "123"
    write_ready_meta(out_dir, "123")
    meta_path = out_dir / "meta.json"
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    raw["documents"] = [{"url": "https://example.test/missing.pdf", "status": "error"}]
    meta_path.write_text(json.dumps(raw), encoding="utf-8")
    assert batch.complaint_has_card(out_dir)
    assert not batch.complaint_ready(out_dir)


def test_corrupt_meta_is_reported_not_raised(tmp_path: Path) -> None:
    batch = load_batch_module()
    out_dir = tmp_path / "123"
    out_dir.mkdir()
    (out_dir / "meta.json").write_text("{broken", encoding="utf-8")
    summary = batch.summarize_dir(out_dir)
    assert summary["has_meta"] is True
    assert summary["meta_error"]


def test_document_error_is_in_summary(tmp_path: Path) -> None:
    batch = load_batch_module()
    out_dir = tmp_path / "123"
    write_ready_meta(out_dir, "123")
    meta_path = out_dir / "meta.json"
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    raw["documents"] = [
        {"title": "decision.pdf", "status": "error", "error": "timeout"}
    ]
    meta_path.write_text(json.dumps(raw), encoding="utf-8")
    summary = batch.summarize_dir(out_dir)
    assert summary["document_errors"] == ["decision.pdf: timeout"]


def test_successful_batch_has_no_inter_complaint_sleep(tmp_path: Path, monkeypatch) -> None:
    batch = load_batch_module()
    numbers = tmp_path / "numbers.txt"
    numbers.write_text("111\n222\n", encoding="utf-8")
    sleeps: list[float] = []

    async def fake_fetch(number: str, out_root: Path, **_kwargs: object) -> Path:
        out_dir = out_root / number
        write_ready_meta(out_dir, number)
        return out_dir

    async def fake_finish(_tasks: list) -> list[dict]:
        return []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(batch, "fetch_complaint_async", fake_fetch)
    monkeypatch.setattr(batch, "finish_heavy", fake_finish)
    monkeypatch.setattr(batch.asyncio, "sleep", fake_sleep)

    rc = batch.main(
        [
            "--numbers-file",
            str(numbers),
            "--out-root",
            str(tmp_path / "out"),
            "--report-dir",
            str(tmp_path / "reports"),
            "--no-with-notice",
        ]
    )
    assert rc == 0
    assert sleeps == []
    rows = [
        json.loads(line)
        for line in next((tmp_path / "reports").glob("batch_*.jsonl"))
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["status"] for row in rows] == ["ok", "ok"]


def test_two_workers_overlap_complaints_without_reordering_report(
    tmp_path: Path, monkeypatch
) -> None:
    batch = load_batch_module()
    numbers = tmp_path / "numbers.txt"
    numbers.write_text("111\n222\n", encoding="utf-8")
    active = 0
    peak = 0

    async def fake_fetch(number: str, out_root: Path, **_kwargs: object) -> Path:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01 if number == "222" else 0.02)
        active -= 1
        out_dir = out_root / number
        write_ready_meta(out_dir, number)
        return out_dir

    monkeypatch.setattr(batch, "fetch_complaint_async", fake_fetch)
    rc = batch.main([
        "--numbers-file", str(numbers), "--out-root", str(tmp_path / "out"),
        "--report-dir", str(tmp_path / "reports"), "--no-with-notice",
        "--workers", "2",
    ])
    assert rc == 0
    assert peak == 2
    rows = [
        json.loads(line) for line in next((tmp_path / "reports").glob("batch_*.jsonl"))
        .read_text(encoding="utf-8").splitlines()
    ]
    assert [row["complaint_number"] for row in rows] == ["111", "222"]
    assert all("complaint_s" in row for row in rows)


def test_retry_reuses_verified_attachment_and_fetches_only_missing(
    tmp_path: Path, monkeypatch
) -> None:
    from ingest.fas.download import ComplaintMeta, download_listed_documents

    files = tmp_path / "files"
    files.mkdir()
    cached_data = b"old attachment"
    (files / "old.pdf").write_bytes(cached_data)
    (tmp_path / "meta.json").write_text(json.dumps({"documents": [{
        "url": "https://example.test/old.pdf", "status": "downloaded",
        "path": "files/old.pdf", "sha256": hashlib.sha256(cached_data).hexdigest(),
    }]}), encoding="utf-8")
    fetched: list[str] = []

    async def fake_download(url: str, **_kwargs: object) -> tuple[bytes, str, str]:
        fetched.append(url)
        return b"%PDF-1.4 fresh", "application/pdf", url

    async def immediate_thread(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr("ingest.fas.download.download_url", fake_download)
    monkeypatch.setattr("ingest.fas.download.asyncio.to_thread", immediate_thread)
    meta = ComplaintMeta(complaint_number="123", documents=[
        {"url": "https://example.test/old.pdf", "title": "old.pdf"},
        {"url": "https://example.test/new.pdf", "title": "new.pdf"},
    ])
    result = asyncio.run(asyncio.wait_for(download_listed_documents(meta, tmp_path), 3))
    assert fetched == ["https://example.test/new.pdf"]
    assert all(doc["status"] == "downloaded" for doc in result.documents)
    assert (files / "old.pdf").read_bytes() == cached_data


def test_unicode_url_is_encoded_before_request(monkeypatch) -> None:
    from ingest.fas.download import http_get

    requests: list[str] = []

    class FakeResponse:
        headers = {"Content-Type": "text/html"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def geturl(self):
            return requests[-1]

        def read(self, *_args):
            return b"ok"

    def fake_urlopen(request, **_kwargs):
        requests.append(request.full_url)
        return FakeResponse()

    monkeypatch.setattr("ingest.fas.download.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("ingest.fas.download.time.sleep", lambda _seconds: None)
    http_get("https://example.test/card?complaintNumber=2026001А9274002173&backUrl=")
    assert requests == [
        "https://example.test/card?complaintNumber=2026001%D0%909274002173&backUrl="
    ]


def test_long_cyrillic_attachment_name_fits_filesystem(tmp_path: Path) -> None:
    from ingest.fas.download import guess_filename

    title = "Определение об исправлении допущенной технической ошибки " * 5 + ".pdf"
    filename = guess_filename(
        "https://example.test/documentIcrDownload?documentId=1",
        title,
        "application/pdf",
        1,
    )
    assert filename.endswith(".pdf")
    assert len(filename.encode("utf-8")) <= 180
    (tmp_path / filename).write_bytes(b"%PDF-1.4")


def test_complaint_card_tab_is_not_an_attachment() -> None:
    from ingest.fas.download import parse_document_links

    html = (
        '<a href="/epz/complaint/card/complaint-information.html?'
        'complaintNumber=2026001А9274002173&backUrl=">Сведения жалобы</a>'
        '<a href="/controls/documentIcrDownload?documentId=1">Решение.pdf</a>'
    )
    links = parse_document_links(html)
    assert len(links) == 1
    assert "documentIcrDownload" in links[0].url


def test_existing_link_failure_is_partial_and_reported(tmp_path: Path, monkeypatch) -> None:
    batch = load_batch_module()
    number = "333"
    numbers = tmp_path / "numbers.txt"
    numbers.write_text(number + "\n", encoding="utf-8")
    out_root = tmp_path / "out"
    write_ready_meta(out_root / number, number)

    async def fake_attach(*_args: object, **_kwargs: object) -> list[Path]:
        raise ValueError("broken notice meta")

    async def fake_finish(_tasks: list) -> list[dict]:
        return []

    monkeypatch.setattr(batch, "attach_notices_async", fake_attach)
    monkeypatch.setattr(batch, "finish_heavy", fake_finish)

    rc = batch.main(
        [
            "--numbers-file",
            str(numbers),
            "--out-root",
            str(out_root),
            "--notice-out-root",
            str(tmp_path / "notices"),
            "--report-dir",
            str(tmp_path / "reports"),
            "--sleep",
            "0",
        ]
    )
    assert rc == 1
    row = json.loads(
        next((tmp_path / "reports").glob("batch_*.jsonl"))
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert row["status"] == "partial"
    assert "broken notice meta" in row["error"]


def test_http_404_is_not_retried(monkeypatch) -> None:
    from ingest.fas.download import http_get

    calls = 0
    sleeps: list[float] = []

    def fake_urlopen(*_args: object, **_kwargs: object) -> None:
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(
            "https://example.test/missing", 404, "Not Found", hdrs=None, fp=None
        )

    monkeypatch.setattr("ingest.fas.download.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("ingest.fas.download.time.sleep", sleeps.append)

    with pytest.raises(urllib.error.HTTPError) as raised:
        http_get("https://example.test/missing", retries=3)
    assert raised.value.code == 404
    assert calls == 1
    assert sleeps == []
