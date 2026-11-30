"""Offline tests for the conservative EIS-action prefilter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prefilter_complaints.py"


def load_module():
    spec = importlib.util.spec_from_file_location("prefilter_complaints_under_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_queue_only_contains_numbers_after_marker(tmp_path: Path) -> None:
    module = load_module()
    path = tmp_path / "numbers.txt"
    path.write_text("111\n222\n222\n2026001А9274002173\n", encoding="utf-8")
    assert module.load_queue(path, start_after="111") == ["222", "2026001А9274002173"]
    with pytest.raises(ValueError, match="start-after"):
        module.load_queue(path, start_after="999")


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("Заказчик в части установленных положений извещения", ("candidate", "published_notice_condition")),
        ("Комиссия при рассмотрении заявок", ("exclude", "application_review")),
        ("Комиссия при оценке заявок", ("exclude", "application_evaluation")),
        ("Действия оператора электронной площадки", ("exclude", "platform_action")),
        (None, ("hold", "missing_action")),
    ],
)
def test_action_mapping(action: str | None, expected: tuple[str, str]) -> None:
    assert load_module().classify_action(action) == expected


def test_candidate_requires_procurement_and_upheld_status(tmp_path: Path) -> None:
    module = load_module()
    number = "123"
    out_dir = tmp_path / number
    (out_dir / "text").mkdir(parents=True)
    (out_dir / "meta.json").write_text(json.dumps({"documents": [], "extracted": []}), encoding="utf-8")
    card = out_dir / "text/card_information.txt"
    card.write_text(
        "Признана обоснованной\nНомер извещения\n0123456789012345678\n"
        "Обжалуемые действия\nЗаказчик в части установленных положений извещения\n",
        encoding="utf-8",
    )
    assert module.inspect_complaint(number, tmp_path)["status"] == "candidate"
    card.write_text(
        "Обжалуемые действия\nЗаказчик в части установленных положений извещения\n",
        encoding="utf-8",
    )
    row = module.inspect_complaint(number, tmp_path)
    assert (row["status"], row["reason"]) == (
        "hold", "missing_upheld_status_or_procurement_id"
    )


def test_candidate_with_incomplete_files_is_held(tmp_path: Path) -> None:
    module = load_module()
    number = "123"
    out_dir = tmp_path / number
    (out_dir / "text").mkdir(parents=True)
    (out_dir / "meta.json").write_text(
        json.dumps({"documents": [], "extracted": [{"method": "error"}]}),
        encoding="utf-8",
    )
    (out_dir / "text/card_information.txt").write_text(
        "Признана обоснованной\nНомер извещения\n0123456789012345678\n"
        "Обжалуемые действия\nЗаказчик в части установленных положений извещения\n",
        encoding="utf-8",
    )
    row = module.inspect_complaint(number, tmp_path)
    assert (row["status"], row["reason"]) == ("hold", "incomplete_complaint_files")
