"""No-network checks of public-law summary generation."""

from __future__ import annotations

import io
import json

from scripts import build_article_summaries as module
from schemas.corpus import NormUnit


def test_summary_request_uses_article_text_and_valid_json(monkeypatch) -> None:
    unit = NormUnit(
        norm_id="44FZ:2026-08-04:art.1", edition_id="2026-08-04", article="1",
        level="article", title="Предмет", text="Статья 1. Закон регулирует закупки.",
        char_start=0, char_end=36, order=1,
    )
    sent = []

    def urlopen(outbound, timeout):
        sent.append(json.loads(outbound.data))
        answer = {"summary": "Статья регулирует закупки для государственных и муниципальных нужд.", "facets": []}
        return io.BytesIO(json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}],
            "usage": {"prompt_tokens": 10},
        }).encode())

    monkeypatch.setattr(module.request, "urlopen", urlopen)
    row = module.summarize(unit, "fake-token", 1)
    assert row["norm_id"] == unit.norm_id
    assert row["model"] == module.MODEL
    assert sent[0]["messages"][1]["content"].endswith(unit.text)
    assert "gold_norms" not in json.dumps(sent[0])
