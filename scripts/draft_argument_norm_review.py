#!/usr/bin/env python3
"""Draft, never adjudicate, unresolved argument/notice/FAS links with DeepSeek.

The source texts and model responses stay in gitignored data/analysis. Run
``preview`` first to inspect the exact outbound payloads. The model's output is
only a review aid; ``materialize_argument_norm_adjudication.py`` still requires
an independently checked manual label with exact source spans.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib import error, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_deepseek_dev_comparison import api_key  # noqa: E402

MODEL = "deepseek-v4-pro"
ENDPOINT = "https://api.deepseek.com/chat/completions"
PROMPT = (
    "Ты помогаешь разметчику жалоб по 44-ФЗ. Выбери один конкретный довод "
    "заявителя об условии извещения. Решение ФАС служит только для проверки "
    "именно этого довода: общий итог жалобы и внеплановые нарушения не подходят. "
    "Если довод отклонён, укажи rejected. Если связь неясна, укажи unclear. "
    "Если подтверждён, укажи confirmed. Цитаты complaint_quote и "
    "fas_quote должны быть дословными подстроками соответственно жалобы и "
    "решения. Норма должна быть прямо связана с выбранным доводом. "
    "В complaint_quote и fas_quote выбирай короткую (до 160 символов) "
    "буквальную цитату без пересказа и без склейки несоседних предложений. "
    "В norm_quote цитируй именно фразу ВЫВОДА ФАС, где названо нарушение "
    "конкретной статьи, части или пункта; не пересказывай текст закона. "
    "Кандидатные фрагменты извещения могут быть нерелевантны: не угадывай "
    "условие по первому совпадению. При отсутствии надёжного фрагмента верни "
    "notice_candidate_id=null. Верни JSON с ключами status, argument_summary, "
    "complaint_quote, fas_quote, norm_quote, norm_reference, "
    "notice_candidate_id, notice_quote, explanation. Не придумывай цитат."
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def source_text(path: str, limit: int) -> str:
    text = Path(path).read_text(encoding="utf-8")
    if len(text) <= limit:
        return text
    head = limit * 3 // 4
    return text[:head] + "\n[СЕРЕДИНА ТЕКСТА ОПУЩЕНА]\n" + text[-(limit - head):]


def candidate_passages(row: dict, candidate_row: dict | None,
                       screen_row: dict | None) -> list[dict]:
    raw = []
    if candidate_row:
        for item in candidate_row.get("candidates", [])[:12]:
            raw.append((item["document_path"], item["document_quote"]))
    if screen_row:
        for item in screen_row.get("candidates", [])[:8]:
            raw.append((item["path"], item["quote"]))
    raw.insert(0, (row["notice_candidate"]["path"], row["notice_candidate"]["quote"]))
    seen: set[tuple[str, str]] = set()
    output = []
    for path, quote in raw:
        key = (Path(path).name, quote[:600])
        if key in seen:
            continue
        seen.add(key)
        output.append({"id": f"n{len(output)}", "file": Path(path).name,
                       "quote": quote[:1000]})
        if len(output) == 6:
            break
    return output


def prepare(row: dict, candidate_row: dict | None,
            screen_row: dict | None) -> dict:
    if row["linked_decision_path"] is None:
        raise ValueError("cannot draft without linked FAS decision")
    complaint = source_text(row["complaint_source"], 24000)
    decision = source_text(row["linked_decision_path"], 50000)
    candidates = candidate_passages(row, candidate_row, screen_row)
    user = json.dumps({"complaint": complaint, "fas_decision": decision,
                       "notice_candidates": candidates}, ensure_ascii=False)
    payload = {"model": MODEL,
               "messages": [{"role": "system", "content": PROMPT},
                            {"role": "user", "content": user}],
               "response_format": {"type": "json_object"},
               "thinking": {"type": "disabled"}, "max_tokens": 1800,
               "stream": False}
    return {"complaint_number": row["complaint_number"],
            "source_sha256": {"complaint": row["complaint_source_sha256"],
                              "decision": row["linked_decision_sha256"]},
            "payload": payload}


def literal_source_quote(source: str, model_quote: str, label: str) -> tuple[str, str]:
    """Resolve whitespace-only model formatting back to a literal source span."""
    if not isinstance(model_quote, str) or not model_quote.strip():
        raise ValueError(f"model {label} quote is empty")
    if model_quote in source:
        return model_quote, "exact"
    needle = re.sub(r"\s+", " ", model_quote).strip()
    tokens = re.split(r"\s+", needle)
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    matches = list(re.finditer(pattern, source))
    if len(matches) != 1:
        raise ValueError(f"model {label} quote not exact (whitespace-only match count={len(matches)})")
    match = matches[0]
    return source[match.start():match.end()], "whitespace_restored"


def validate_draft(prepared: dict, draft: dict) -> dict:
    if draft.get("status") not in {"confirmed", "rejected", "unclear"}:
        raise ValueError("invalid model status")
    data = json.loads(prepared["payload"]["messages"][1]["content"])
    resolved = {}
    modes = {}
    for key, source, label in (
        ("complaint_quote", data["complaint"], "complaint"),
        ("fas_quote", data["fas_decision"], "FAS"),
    ):
        resolved[key], modes[key] = literal_source_quote(source, draft.get(key), label)
    norm_quote = draft.get("norm_quote")
    if draft["status"] == "confirmed":
        resolved["norm_quote"], modes["norm_quote"] = literal_source_quote(
            data["fas_decision"], norm_quote, "norm")
    notice_id = draft.get("notice_candidate_id")
    notice_quote = draft.get("notice_quote")
    if notice_id is not None:
        candidates = {item["id"]: item["quote"] for item in data["notice_candidates"]}
        if notice_id not in candidates:
            raise ValueError("model notice candidate ID not found")
        resolved["notice_quote"], modes["notice_quote"] = literal_source_quote(
            candidates[notice_id], notice_quote, "notice")
    return dict(draft, literal_source_quotes=resolved, quote_match_modes=modes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preview", "run", "revalidate"])
    parser.add_argument("--adjudication", type=Path,
                        default=ROOT / "data/analysis/argument_norm_adjudication_batch2.jsonl")
    parser.add_argument("--queue", type=Path,
                        default=ROOT / "data/analysis/argument_norm_review_queue_batch2.jsonl")
    parser.add_argument("--candidates", type=Path,
                        default=ROOT / "data/analysis/condition_pair_review_candidates_batch2.jsonl")
    parser.add_argument("--screens", type=Path,
                        default=ROOT / "data/analysis/argument_condition_locator_screen_batch2.jsonl")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/analysis/argument_norm_deepseek_drafts_batch2.jsonl")
    parser.add_argument("--preview-output", type=Path,
                        default=ROOT / "data/analysis/argument_norm_deepseek_preview_batch2.jsonl")
    parser.add_argument("--limit", type=int, default=5,
                        help="Maximum new calls; raise explicitly after inspecting a preview")
    parser.add_argument("--retry-invalid", action="store_true",
                        help="Retry cases whose previous draft failed quote validation")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    adjudicated = read_jsonl(args.adjudication)
    queue = {row["complaint_number"]: row for row in read_jsonl(args.queue)}
    candidates = {row["complaint_number"]: row for row in read_jsonl(args.candidates)}
    screens = {row["complaint_number"]: row for row in read_jsonl(args.screens)}
    previous = read_jsonl(args.output) if args.output.exists() else []
    latest = {row["complaint_number"]: row for row in previous}
    if args.stage == "revalidate":
        recovered = 0
        for number, old in latest.items():
            if old.get("validation") != "invalid_draft" or number not in queue:
                continue
            prepared = prepare(queue[number], candidates.get(number), screens.get(number))
            if prepared["source_sha256"] != old["source_sha256"]:
                raise ValueError(f"source changed since model response: {number}")
            try:
                draft = validate_draft(prepared, json.loads(old["raw_model_content"]))
            except (ValueError, TypeError):
                continue
            recovered_row = {key: value for key, value in old.items()
                             if key not in {"validation", "validation_error", "raw_model_content"}}
            recovered_row.update(validation="source_spans_verified", draft=draft)
            with args.output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(recovered_row, ensure_ascii=False) + "\n")
            recovered += 1
        remaining_invalid = sum(
            row.get("validation") == "invalid_draft" for row in latest.values()
        ) - recovered
        print(f"revalidated={recovered} remaining_invalid={remaining_invalid}")
        return
    done = {number for number, row in latest.items()
            if not args.retry_invalid or row.get("validation") == "source_spans_verified"}
    pending = [row for row in adjudicated
               if row["status"] == "needs_argument_and_notice_review"
               and row["complaint_number"] not in done]
    prepared = [prepare(queue[row["complaint_number"]],
                        candidates.get(row["complaint_number"]),
                        screens.get(row["complaint_number"]))
                for row in pending[:args.limit]]
    if args.stage == "preview":
        args.preview_output.parent.mkdir(parents=True, exist_ok=True)
        args.preview_output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                           for row in prepared), encoding="utf-8")
        print(f"previewed={len(prepared)} pending={len(pending)} output={args.preview_output}")
        return
    token = api_key(args.env_file)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for row in prepared:
        encoded = json.dumps(row["payload"], ensure_ascii=False).encode("utf-8")
        outbound = request.Request(ENDPOINT, data=encoded, method="POST",
                                   headers={"Authorization": "Bearer " + token,
                                            "Content-Type": "application/json"})
        try:
            with request.urlopen(outbound, timeout=args.timeout) as response:
                body = json.load(response)
            content = body["choices"][0]["message"]["content"]
            result = {"complaint_number": row["complaint_number"],
                      "source_sha256": row["source_sha256"],
                      "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                      "request_sha256": hashlib.sha256(encoded).hexdigest(),
                      "model": body.get("model", MODEL), "usage": body.get("usage")}
            try:
                draft = validate_draft(row, json.loads(content))
                result.update(validation="source_spans_verified", draft=draft)
            except (ValueError, TypeError) as exc:
                result.update(validation="invalid_draft", validation_error=str(exc),
                              raw_model_content=content)
        except (error.URLError, TimeoutError, OSError, KeyError, IndexError,
                ValueError, TypeError) as exc:
            print(f"failed {row['complaint_number']}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            break
        with args.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"drafted {row['complaint_number']} validation={result['validation']}",
              flush=True)


if __name__ == "__main__":
    main()
