from index.norm_catalog import build_catalog
from schemas.corpus import NormUnit


def unit(norm_id: str, level: str, text: str, order: int,
         parent: str | None = None) -> NormUnit:
    return NormUnit(norm_id=norm_id, edition_id="test", article="42",
                    part="2" if level != "article" else None,
                    point=str(order - 1) if level == "point" else None,
                    level=level, parent_norm_id=parent, title="Извещение" if level == "article" else None,
                    text=text, char_start=order * 100, char_end=order * 100 + len(text),
                    order=order, is_retrieval_unit=level != "article")


def test_point_cue_keeps_parent_duty_and_source_reference() -> None:
    article = "44FZ:test:art.42"
    part = article + ":ch.2"
    point = part + ":p.1"
    units = {
        article: unit(article, "article", "Статья 42. Извещение", 0),
        part: unit(part, "part", "2. Извещение должно содержать документы:\n"
                   "1) описание объекта в соответствии со статьёй 33;", 1, article),
        point: unit(point, "point", "1) описание объекта в соответствии со статьёй 33;", 2, part),
        "44FZ:test:art.33": NormUnit(norm_id="44FZ:test:art.33", edition_id="test",
                                      article="33", level="article", parent_norm_id=None,
                                      text="Статья 33", char_start=0, char_end=9, order=3),
    }
    views, refs = build_catalog(units)
    cue = next(view for view in views["source_cue"] if view.norm_ids == (point,))
    assert "должно содержать документы" in cue.text
    assert "описание объекта" in cue.text
    assert any(ref.source_norm_id == point and ref.target_article_norm_id == "44FZ:test:art.33"
               for ref in refs)


def test_large_window_maps_only_points_it_overlaps() -> None:
    article = "44FZ:test:art.42"
    part = article + ":ch.2"
    first, last = part + ":p.1", part + ":p.2"
    first_text = "1) " + "условие " * 240
    last_text = "2) другое правило."
    part_text = "2. Документы содержат:\n" + first_text + "\n" + last_text
    units = {
        article: unit(article, "article", "Статья 42. Извещение", 0),
        part: unit(part, "part", part_text, 1, article),
        first: unit(first, "point", first_text, 2, part),
        last: unit(last, "point", last_text, 3, part),
    }
    views, _ = build_catalog(units)
    windows = [view for view in views["window_1500"] if view.article == "42"]
    assert len(windows) >= 2
    assert all(part in view.norm_ids for view in windows)
    assert first in windows[0].norm_ids
    assert last not in windows[0].norm_ids
    assert last in windows[-1].norm_ids
