import json

import pytest

from scripts.draft_argument_norm_review import literal_source_quote, source_text, validate_draft


def test_source_text_preserves_decision_disposition(tmp_path):
    path = tmp_path / "decision.txt"
    path.write_text("начало" + "x" * 100 + "РЕШИЛА")
    text = source_text(str(path), 40)
    assert text.startswith("начало")
    assert text.endswith("РЕШИЛА")
    assert "ОПУЩЕНА" in text


def test_validate_draft_checks_all_quotes():
    prepared = {"payload": {"messages": [{"content": ""}, {"content": json.dumps({
        "complaint": "Обжалуется пункт 5.",
        "fas_decision": "Довод обоснован. Нарушена часть 3 статьи 7.",
        "notice_candidates": [{"id": "n0", "quote": "Пункт 5: текст"}],
    })}]}}
    draft = {"status": "confirmed", "complaint_quote": "Обжалуется пункт 5",
             "fas_quote": "Довод обоснован", "norm_quote": "часть 3 статьи 7",
             "notice_candidate_id": "n0", "notice_quote": "Пункт 5"}
    resolved = validate_draft(prepared, draft)
    assert resolved["literal_source_quotes"]["fas_quote"] == "Довод обоснован"
    assert resolved["quote_match_modes"]["fas_quote"] == "exact"
    with pytest.raises(ValueError, match="notice quote"):
        validate_draft(prepared, dict(draft, notice_quote="выдумано"))
    with pytest.raises(ValueError, match="norm quote"):
        validate_draft(prepared, dict(draft, norm_quote="статья 99"))


def test_whitespace_can_be_restored_but_words_cannot():
    source = "Комиссия пришла к выводу о\nнарушении части 3 статьи 7."
    quote, mode = literal_source_quote(
        source, "выводу о нарушении части 3 статьи 7", "FAS")
    assert quote == "выводу о\nнарушении части 3 статьи 7"
    assert mode == "whitespace_restored"
    with pytest.raises(ValueError, match="not exact"):
        literal_source_quote(source, "выводу о нарушении части 2 статьи 7", "FAS")
