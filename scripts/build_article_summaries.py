#!/usr/bin/env python3
"""Summarize active articles from public law text only; resumable local cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import error, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import active_articles, source_hash, summary_cards  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402

MODEL = "deepseek-v4-pro"
ENDPOINT = "https://api.deepseek.com/chat/completions"
PROMPT = (
    "Ты составляешь поисковую карточку статьи 44-ФЗ. Используй ТОЛЬКО данный текст статьи; "
    "не используй жалобы, судебные решения или предположения. Верни JSON с ключами "
    "summary (80–150 слов о регулируемых ситуациях, обязанностях и ограничениях) и "
    "facets (список до трёх кратких независимых аспектов статьи). "
    "Не добавляй несуществующие требования. Не цитируй текст как доказательство; это поисковая аннотация. "
    "Для короткой статьи facets может быть пустым списком."
)
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()


def api_key(env_file: Path) -> str:
    value = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if value:
        return value
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.removeprefix("export ").strip() == "DEEPSEEK_API_KEY":
                return value.strip().strip('"\'')
    raise RuntimeError("DEEPSEEK_API_KEY missing from environment and local .env")


def summarize(unit: NormUnit, token: str, timeout: int) -> dict:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": f"Верни JSON. Статья {unit.article}:\n{unit.text}"},
        ],
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
        "max_tokens": 1800,
        "stream": False,
    }
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            outbound = request.Request(
                ENDPOINT, data=encoded, method="POST",
                headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
            )
            started = time.perf_counter()
            with request.urlopen(outbound, timeout=timeout) as response:
                body = json.load(response)
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("summary response truncated")
            answer = json.loads(choice["message"]["content"])
            if len(unit.text) <= 10000:
                answer["facets"] = []
            else:
                answer["facets"] = answer.get("facets", [])[:3]
            record = {
                "norm_id": unit.norm_id,
                "source_sha256": source_hash(unit),
                "model": MODEL,
                "prompt_sha256": PROMPT_SHA256,
                "summary": answer["summary"],
                "facets": answer["facets"],
                "usage": body.get("usage", {}),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
            summary_cards(unit, record)
            return record
        except (error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"summary failed for {unit.norm_id}: {type(last_error).__name__}") from last_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edition-dir", type=Path, default=ROOT / "data/law/2026-08-04")
    parser.add_argument("--out", type=Path, default=ROOT / "data/analysis/article_summaries_deepseek.jsonl")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="for a small API smoke run")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    units = active_articles(args.edition_dir / "norm_units.jsonl")
    if args.limit is not None:
        units = units[:args.limit]
    previous = {}
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["norm_id"] in previous:
                    raise ValueError("duplicate summary in cache")
                previous[row["norm_id"]] = row
    pending = []
    for unit in units:
        old = previous.get(unit.norm_id)
        if old:
            if old["source_sha256"] != source_hash(unit) or old["model"] != MODEL or old["prompt_sha256"] != PROMPT_SHA256:
                raise ValueError(f"stale summary cache: {unit.norm_id}")
            summary_cards(unit, old)
        else:
            pending.append(unit)
    print(f"valid cached={len(units)-len(pending)} pending={len(pending)} total={len(units)}", flush=True)
    if not pending:
        return
    token = api_key(args.env_file)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(summarize, unit, token, args.timeout): unit for unit in pending}
        for future in as_completed(futures):
            unit = futures[future]
            row = future.result()
            with args.out.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"saved {unit.norm_id} ({len(row['summary'])} chars)", flush=True)


if __name__ == "__main__":
    main()
