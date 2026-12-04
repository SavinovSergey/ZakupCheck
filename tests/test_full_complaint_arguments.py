from __future__ import annotations

import re

from scripts.materialize_full_complaint_arguments import body_span, marker_span
from scripts.run_frozen_article_rrf import dense_query_windows, query_text, query_token_count


class WordTokenizer:
    def __call__(self, text, *, add_special_tokens=True, return_offsets_mapping=False,
                 truncation=False, verbose=False):
        matches = list(re.finditer(r"\S+", text))
        result = {"input_ids": list(range(len(matches) + (2 if add_special_tokens else 0)))}
        if return_offsets_mapping:
            result["offset_mapping"] = [match.span() for match in matches]
        return result


def test_full_ground_stops_at_next_ground() -> None:
    source = "Введение.\n__Довод 1__\nПервый абзац.\nВторой абзац.\n__Довод 2__\nИной вопрос."
    start, end = marker_span(source, "__Довод 1__", "__Довод 2__")
    assert source[start:end].startswith("__Довод 1__")
    assert "Второй абзац." in source[start:end]
    assert "Иной вопрос" not in source[start:end]


def test_body_keeps_argument_but_stops_before_request() -> None:
    source = "# ЖАЛОБА\nОбстоятельства.\nПросим объяснить условие.\nВывод.\nПРОШУ:\nВыдать предписание."
    start, end = body_span(source, source.index("Обстоятельства"))
    assert "Просим объяснить условие" in source[start:end]
    assert "Вывод." in source[start:end]
    assert "Выдать предписание" not in source[start:end]


def test_body_skips_address_block_and_relief_heading() -> None:
    source = ("Адресат и контакты.\n## ЖАЛОБА\nПолный довод.\n"
              "3. Просительная часть\nПризнать жалобу обоснованной.")
    start, end = body_span(source, source.index("Полный довод"))
    assert source[start:end].startswith("## ЖАЛОБА")
    assert "Полный довод." in source[start:end]
    assert "Признать жалобу" not in source[start:end]


def test_long_dense_query_covers_every_argument_token_and_repeats_claim() -> None:
    tokenizer = WordTokenizer()
    argument = " ".join(f"word{i}" for i in range(90))
    query = f"Довод участника: {argument}\nОспариваемое условие: спорное условие"
    windows = dense_query_windows(query, tokenizer, max_tokens=65, overlap=5)
    assert len(windows) > 1
    assert all(query_token_count(tokenizer, window) <= 65 for window in windows)
    assert all(window.endswith("спорное условие") for window in windows)
    assert all(any(f"word{i}" in window.split() for window in windows) for i in range(90))


def test_long_argument_only_view_covers_all_tokens() -> None:
    tokenizer = WordTokenizer()
    argument = " ".join(f"word{i}" for i in range(90))
    row = {"case_id": "case", "blind_query":
           f"Довод участника: {argument}\nОспариваемое условие: спорное условие"}
    query = query_text(row, "blind_argument_only")
    windows = dense_query_windows(query, tokenizer, max_tokens=65, overlap=5)
    assert len(windows) > 1
    assert all(query_token_count(tokenizer, window) <= 65 for window in windows)
    assert all(any(f"word{i}" in window.split() for window in windows) for i in range(90))
    assert all("Оспариваемое условие:" not in window for window in windows)
