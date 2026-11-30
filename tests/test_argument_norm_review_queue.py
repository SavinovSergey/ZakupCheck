"""The legal review queue must not invent a verified norm label."""

from scripts import build_argument_norm_review_queue as review
from scripts.build_argument_norm_review_queue import claim_excerpt, source_refs


def test_source_refs_keeps_explicit_hierarchy() -> None:
    text = "Нарушен пункт 1 части 1 статьи 33 Закона № 44-ФЗ."
    refs = source_refs(text, {"33"})
    assert len(refs) == 1
    assert (refs[0]["article"], refs[0]["part"], refs[0]["point"]) == ("33", "1", "1")


def test_source_refs_does_not_take_other_law_as_44fz() -> None:
    assert source_refs("Нарушена статья 5 Гражданского кодекса.", {"5"}) == []


def test_source_refs_does_not_infer_missing_part() -> None:
    refs = source_refs("Пункт 1 статьи 33 Закона № 44-ФЗ.", {"33"})
    assert refs[0]["part"] is None
    assert refs[0]["point"] == "1"


def test_source_refs_does_not_attach_earlier_unrelated_point() -> None:
    refs = source_refs("Пункт 3 инструкции. Нарушена часть 5 статьи 42 Закона № 44-ФЗ.", {"42"})
    assert (refs[0]["part"], refs[0]["point"]) == ("5", None)


def test_claim_excerpt_is_exact_source_text() -> None:
    text = "x" * 500 + "Довод № 1. Неясное условие извещения."
    excerpt = claim_excerpt(text)
    assert text[excerpt["char_start"]:excerpt["char_end"]] == excerpt["quote"]
    assert excerpt["quote"].startswith("Довод № 1")


def test_linked_decision_ignores_unrelated_attached_precedent(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(review, "ROOT", tmp_path)
    root = tmp_path / "data/raw/fas/123/text"
    root.mkdir(parents=True)
    (root / "Приложение Решение.txt").write_text(
        "РЕШЕНИЕ по закупке 999; другая статья. РЕШИЛА: отказать.", encoding="utf-8")
    current = root / "Решение по жалобе.txt"
    current.write_text("РЕШЕНИЕ по закупке 456. РЕШИЛА: жалоба обоснована.",
                       encoding="utf-8")
    assert review.linked_decision("123", "456")[0] == current
    assert review.linked_decision("123", "999") == (None, None)


def test_linked_decision_rejects_ambiguous_current_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(review, "ROOT", tmp_path)
    root = tmp_path / "data/raw/fas/123/text"
    root.mkdir(parents=True)
    for name in ("Решение 1.txt", "Решение 2.txt"):
        (root / name).write_text(f"РЕШЕНИЕ закупка 456. РЕШИЛА: {name}", encoding="utf-8")
    assert review.linked_decision("123", "456") == (None, None)


def test_linked_decision_accepts_nameless_decision_with_matching_content(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(review, "ROOT", tmp_path)
    root = tmp_path / "data/raw/fas/123/text"
    root.mkdir(parents=True)
    current = root / "105-123.txt"
    current.write_text("РЕШЕНИЕ по закупке 456. РЕШИЛА: жалоба обоснована.",
                       encoding="utf-8")
    assert review.linked_decision("123", "456")[0] == current
