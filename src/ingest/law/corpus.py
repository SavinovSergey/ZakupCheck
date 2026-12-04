"""Сборка NormUnit + structural/fixed-window Chunk из blocks.jsonl (DESIGN §4.2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from schemas.corpus import Chunk, NormUnit

PART_RE = re.compile(r"^(\d+(?:\.\d+)?)\.\s+(.*)$", re.S)
POINT_RE = re.compile(r"^(\d+(?:\.\d+)?)\)\s+(.*)$", re.S)
SUBPOINT_RE = re.compile(r"^([а-яёa-z])\)\s+(.*)$", re.S | re.I)
ARTICLE_RE = re.compile(r"^Статья\s+(\d+(?:\.\d+)?)\.?\s*(.*)$")
ARTICLE_REPEALED_RE = re.compile(
    r"(?:^\(Статья\s+утратила\s+силу\b|\(Утратила\s+силу\s*-)",
    re.I,
)

DEFAULT_MAX_CHUNK = 2000
DEFAULT_WINDOW_OVERLAP = 200


@dataclass
class _Seg:
    text: str
    char_start: int
    char_end: int


@dataclass
class _Point:
    number: str
    segs: list[_Seg] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.segs)

    @property
    def char_start(self) -> int:
        return self.segs[0].char_start

    @property
    def char_end(self) -> int:
        return self.segs[-1].char_end


@dataclass
class _Part:
    number: str
    header: _Seg | None = None
    points: list[_Point] = field(default_factory=list)
    # текст части без пунктов (если пунктов нет) или «хвост»
    loose: list[_Seg] = field(default_factory=list)

    def full_text(self) -> str:
        parts: list[str] = []
        if self.header:
            parts.append(self.header.text)
        for p in self.points:
            parts.append(p.text)
        for s in self.loose:
            parts.append(s.text)
        return "\n".join(parts)

    def span(self) -> tuple[int, int]:
        starts: list[int] = []
        ends: list[int] = []
        if self.header:
            starts.append(self.header.char_start)
            ends.append(self.header.char_end)
        for p in self.points:
            starts.append(p.char_start)
            ends.append(p.char_end)
        for s in self.loose:
            starts.append(s.char_start)
            ends.append(s.char_end)
        if not starts:
            return 0, 0
        return min(starts), max(ends)


@dataclass
class _Article:
    number: str
    title: str | None
    title_seg: _Seg
    parts: list[_Part] = field(default_factory=list)
    # тело до первой части (редко)
    preamble: list[_Seg] = field(default_factory=list)


def article_is_repealed(article: _Article) -> bool:
    """True only for a whole-article repeal marker, not a repealed subclause."""
    return not article.parts and any(
        ARTICLE_REPEALED_RE.search(segment.text) for segment in article.preamble
    )


def article_repeal_note(article: _Article) -> str | None:
    return next(
        (
            segment.text
            for segment in article.preamble
            if ARTICLE_REPEALED_RE.search(segment.text)
        ),
        None,
    )


def article_body(article: _Article) -> str:
    """Unnumbered article body used when the law has no parts."""
    return "\n".join(segment.text for segment in article.preamble).strip()


def make_norm_id(edition_id: str, article: str, part: str | None = None, point: str | None = None) -> str:
    nid = f"44FZ:{edition_id}:art.{article}"
    if part is not None:
        nid += f":ch.{part}"
    if point is not None:
        nid += f":p.{point}"
    return nid


def parse_articles(blocks: list[dict]) -> list[_Article]:
    articles: list[_Article] = []
    cur: _Article | None = None
    cur_part: _Part | None = None
    cur_point: _Point | None = None

    def finish_point() -> None:
        nonlocal cur_point
        cur_point = None

    def finish_part() -> None:
        nonlocal cur_part, cur_point
        cur_point = None
        cur_part = None

    for b in blocks:
        kind = b["kind"]
        text = b["text"]
        seg = _Seg(text=text, char_start=b["char_start"], char_end=b["char_end"])

        if kind == "article_title":
            finish_part()
            m = ARTICLE_RE.match(text)
            if not m:
                continue
            cur = _Article(
                number=m.group(1),
                title=(m.group(2).strip() or None),
                title_seg=seg,
            )
            articles.append(cur)
            cur_part = None
            cur_point = None
            continue

        if kind == "chapter_title" and cur is not None and ARTICLE_REPEALED_RE.search(text):
            # Backward-compatible recovery for blocks produced before the HTML
            # classifier distinguished article status notes from headings.
            finish_part()
            cur.preamble.append(seg)
            continue

        if kind == "chapter_title":
            finish_part()
            cur = None
            continue

        if kind != "body" or cur is None:
            continue

        if m := PART_RE.match(text):
            finish_point()
            cur_part = _Part(number=m.group(1), header=seg)
            cur.parts.append(cur_part)
            cur_point = None
            continue

        if m := POINT_RE.match(text):
            if cur_part is None:
                # пункт без объявленной части — синтетическая часть "0"
                cur_part = _Part(number="0")
                cur.parts.append(cur_part)
            cur_point = _Point(number=m.group(1), segs=[seg])
            cur_part.points.append(cur_point)
            continue

        if SUBPOINT_RE.match(text) or (cur_point is not None and not PART_RE.match(text)):
            # подпункты и продолжения → в текущий пункт (вариант B)
            if cur_point is not None:
                cur_point.segs.append(seg)
            elif cur_part is not None:
                cur_part.loose.append(seg)
            else:
                cur.preamble.append(seg)
            continue

        # прочий текст
        if cur_point is not None:
            cur_point.segs.append(seg)
        elif cur_part is not None:
            cur_part.loose.append(seg)
        else:
            cur.preamble.append(seg)

    return articles


def build_norm_units(edition_id: str, articles: list[_Article]) -> list[NormUnit]:
    units: list[NormUnit] = []
    order = 0

    for art in articles:
        art_id = make_norm_id(edition_id, art.number)
        repealed = article_is_repealed(art)
        article_retrieval_unit = not art.parts and bool(article_body(art)) and not repealed
        # текст статьи = заголовок + все части (для get_norm_text уровня article)
        body_parts: list[str] = [art.title_seg.text]
        starts = [art.title_seg.char_start]
        ends = [art.title_seg.char_end]
        for seg in art.preamble:
            body_parts.append(seg.text)
            starts.append(seg.char_start)
            ends.append(seg.char_end)
        for part in art.parts:
            body_parts.append(part.full_text())
            a, b = part.span()
            starts.append(a)
            ends.append(b)
        art_text = "\n\n".join(body_parts)
        units.append(
            NormUnit(
                norm_id=art_id,
                edition_id=edition_id,
                article=art.number,
                level="article",
                parent_norm_id=None,
                title=art.title,
                text=art_text,
                char_start=min(starts),
                char_end=max(ends),
                order=order,
                is_retrieval_unit=article_retrieval_unit,
                is_repealed=repealed,
            )
        )
        order += 1

        for part in art.parts:
            part_id = make_norm_id(edition_id, art.number, part.number)
            p_start, p_end = part.span()
            p_text = part.full_text()
            units.append(
                NormUnit(
                    norm_id=part_id,
                    edition_id=edition_id,
                    article=art.number,
                    part=part.number,
                    level="part",
                    parent_norm_id=art_id,
                    title=None,
                    text=p_text,
                    char_start=p_start,
                    char_end=p_end,
                    order=order,
                    is_retrieval_unit=True,
                )
            )
            order += 1

            for pt in part.points:
                pt_id = make_norm_id(edition_id, art.number, part.number, pt.number)
                units.append(
                    NormUnit(
                        norm_id=pt_id,
                        edition_id=edition_id,
                        article=art.number,
                        part=part.number,
                        point=pt.number,
                        level="point",
                        parent_norm_id=part_id,
                        title=None,
                        text=pt.text,
                        char_start=pt.char_start,
                        char_end=pt.char_end,
                        order=order,
                        is_retrieval_unit=True,
                    )
                )
                order += 1

    return units


def sliding_windows(text: str, char_start: int, max_chunk: int, overlap: int) -> list[tuple[int, int, str]]:
    """Окна в координатах full_text (char_start — начало единицы)."""
    if len(text) <= max_chunk:
        return [(char_start, char_start + len(text), text)]
    step = max(max_chunk - overlap, 1)
    out: list[tuple[int, int, str]] = []
    i = 0
    while i < len(text):
        j = min(i + max_chunk, len(text))
        # стараемся не рвать посередине слова: отодвинуть конец к пробелу
        if j < len(text):
            sp = text.rfind(" ", i + max_chunk // 2, j)
            if sp != -1:
                j = sp
        chunk = text[i:j].strip()
        if chunk:
            # точные оффсеты относительно исходного text
            local_start = text.find(chunk, i, j + 1)
            if local_start < 0:
                local_start = i
            local_end = local_start + len(chunk)
            out.append((char_start + local_start, char_start + local_end, chunk))
        if j >= len(text):
            break
        i = max(j - overlap, i + 1)
    return out


def format_chunk_text(body: str, article_title: str | None, use_prefix: bool) -> str:
    if use_prefix and article_title:
        return f"{article_title}.\n{body}"
    return body


def build_structural_chunks(
    edition_id: str,
    articles: list[_Article],
    *,
    max_chunk: int = DEFAULT_MAX_CHUNK,
    window_overlap: int = DEFAULT_WINDOW_OVERLAP,
    title_prefix: bool = False,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    n = 0

    def add(
        chunking: str,
        body: str,
        char_start: int,
        char_end: int,
        norm_ids: list[str],
        article_title: str | None,
    ) -> None:
        nonlocal n
        n += 1
        chunks.append(
            Chunk(
                chunk_id=f"chk_{edition_id}_{n:05d}",
                edition_id=edition_id,
                chunking=chunking,  # type: ignore[arg-type]
                text=format_chunk_text(body, article_title, title_prefix),
                char_start=char_start,
                char_end=char_end,
                norm_ids=norm_ids,
                max_chunk=max_chunk,
                article_title_prefix=title_prefix,
            )
        )

    for art in articles:
        if not art.parts:
            body = article_body(art)
            if not body or article_is_repealed(art):
                continue
            art_id = make_norm_id(edition_id, art.number)
            start = art.preamble[0].char_start
            end = art.preamble[-1].char_end
            if len(body) <= max_chunk:
                add("article", body, start, end, [art_id], art.title)
            else:
                for w_start, w_end, w_text in sliding_windows(
                    body, start, max_chunk, window_overlap
                ):
                    add("window", w_text, w_start, w_end, [art_id], art.title)
            continue

        for part in art.parts:
            part_id = make_norm_id(edition_id, art.number, part.number)
            point_ids = [
                make_norm_id(edition_id, art.number, part.number, pt.number) for pt in part.points
            ]
            part_text = part.full_text()
            p_start, p_end = part.span()

            if len(part_text) <= max_chunk:
                add(
                    "part",
                    part_text,
                    p_start,
                    p_end,
                    [part_id, *point_ids],
                    art.title,
                )
                continue

            # длинная часть → по пунктам
            if part.points:
                for pt in part.points:
                    pt_id = make_norm_id(edition_id, art.number, part.number, pt.number)
                    if len(pt.text) <= max_chunk:
                        add("point", pt.text, pt.char_start, pt.char_end, [pt_id], art.title)
                    else:
                        for w_start, w_end, w_text in sliding_windows(
                            pt.text, pt.char_start, max_chunk, window_overlap
                        ):
                            add("window", w_text, w_start, w_end, [pt_id], art.title)
                # header + loose без пунктов: если остались и длинные — окна на part
                # (обычно пункты покрывают часть)
            else:
                # нет пунктов — окна по тексту части
                for w_start, w_end, w_text in sliding_windows(
                    part_text, p_start, max_chunk, window_overlap
                ):
                    add("window", w_text, w_start, w_end, [part_id], art.title)

    return chunks


def build_fixed_window_chunks(
    edition_id: str,
    full_text: str,
    units: list[NormUnit],
    *,
    max_chunk: int,
    window_overlap: int = DEFAULT_WINDOW_OVERLAP,
) -> list[Chunk]:
    """Build scheme-B windows over the whole edition text.

    Unlike structural chunks, window boundaries ignore the legal hierarchy.
    Every emitted window receives all active norm ids whose source spans
    intersect it. Windows covering only headings or repealed provisions are
    omitted from the retrieval corpus.
    """
    if max_chunk <= 0:
        raise ValueError("max_chunk must be positive")
    if window_overlap < 0 or window_overlap >= max_chunk:
        raise ValueError("window_overlap must be between zero and max_chunk")

    active = sorted(
        (unit for unit in units if not unit.is_repealed),
        key=lambda unit: (unit.char_start, unit.char_end, unit.norm_id),
    )
    chunks: list[Chunk] = []
    for start, end, text in sliding_windows(
        full_text,
        char_start=0,
        max_chunk=max_chunk,
        overlap=window_overlap,
    ):
        norm_ids = [
            unit.norm_id
            for unit in active
            if unit.char_start < end and start < unit.char_end
        ]
        if not norm_ids:
            continue
        chunks.append(
            Chunk(
                chunk_id=(
                    f"win_{edition_id}_m{max_chunk}_o{window_overlap}_{len(chunks) + 1:05d}"
                ),
                edition_id=edition_id,
                chunking="window",
                text=text,
                char_start=start,
                char_end=end,
                norm_ids=norm_ids,
                max_chunk=max_chunk,
                article_title_prefix=False,
            )
        )
    return chunks


def load_edition_dir(edition_dir: Path) -> tuple[dict, list[dict], str]:
    edition = json.loads((edition_dir / "edition.json").read_text(encoding="utf-8"))
    blocks = [json.loads(l) for l in (edition_dir / "blocks.jsonl").open(encoding="utf-8")]
    full_text = (edition_dir / "full_text.txt").read_text(encoding="utf-8")
    # full_text.txt ends with newline from download
    if full_text.endswith("\n"):
        full_text = full_text[:-1]
    return edition, blocks, full_text


def refresh_blocks_from_raw(edition_dir: Path) -> None:
    """Reparse saved official HTML after parser fixes, without network access."""
    from ingest.law.download import html_to_blocks

    edition = json.loads((edition_dir / "edition.json").read_text(encoding="utf-8"))
    source_html = (edition_dir / "raw" / "source.html").read_text(encoding="utf-8")
    full_text, blocks = html_to_blocks(source_html)
    digest = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    if digest != edition.get("content_sha256"):
        raise AssertionError(
            f"reparsed source hash differs: expected {edition.get('content_sha256')}, got {digest}"
        )
    (edition_dir / "full_text.txt").write_text(full_text + "\n", encoding="utf-8")
    with (edition_dir / "blocks.jsonl").open("w", encoding="utf-8") as handle:
        for block in blocks:
            handle.write(json.dumps(asdict(block), ensure_ascii=False) + "\n")


def build_corpus(
    edition_dir: Path,
    *,
    max_chunk: int = DEFAULT_MAX_CHUNK,
    window_overlap: int = DEFAULT_WINDOW_OVERLAP,
    title_prefix: bool = False,
    chunking: str = "structural",
) -> dict:
    edition_meta, blocks, full_text = load_edition_dir(edition_dir)
    edition_id = edition_meta["edition_id"]
    articles = parse_articles(blocks)
    empty_articles = [art.number for art in articles if not art.parts and not article_body(art)]
    if empty_articles:
        raise AssertionError(f"articles without body or status: {empty_articles}")
    units = build_norm_units(edition_id, articles)
    if chunking == "structural":
        chunks = build_structural_chunks(
            edition_id,
            articles,
            max_chunk=max_chunk,
            window_overlap=window_overlap,
            title_prefix=title_prefix,
        )
    elif chunking == "window":
        if title_prefix:
            raise ValueError("title_prefix is not supported for fixed-window chunks")
        chunks = build_fixed_window_chunks(
            edition_id,
            full_text,
            units,
            max_chunk=max_chunk,
            window_overlap=window_overlap,
        )
    else:
        raise ValueError("chunking must be 'structural' or 'window'")

    # проверка оффсетов NormUnit против full_text (мягкая: текст должен быть substring)
    # жёсткая проверка: char slice ≈ unit.text может расходиться из‑за join "\n" vs "\n\n"
    # поэтому сверяем только что границы монотонны и в пределах файла
    n = len(full_text)
    for u in units:
        if not (0 <= u.char_start <= u.char_end <= n):
            raise AssertionError(f"bad span {u.norm_id}: {u.char_start}:{u.char_end} n={n}")

    units_path = edition_dir / "norm_units.jsonl"
    chunks_path = edition_dir / f"chunks_{chunking}_m{max_chunk}.jsonl"
    # стабильный alias для дефолта
    alias_path = edition_dir / "chunks_structural.jsonl"

    with units_path.open("w", encoding="utf-8") as fh:
        for u in units:
            fh.write(u.model_dump_json() + "\n")

    with chunks_path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")

    if chunking == "structural" and max_chunk == DEFAULT_MAX_CHUNK and not title_prefix:
        alias_path.write_text(chunks_path.read_text(encoding="utf-8"), encoding="utf-8")

    stats = {
        "edition_id": edition_id,
        "articles": len(articles),
        "norm_units": len(units),
        "by_level": {
            "article": sum(1 for u in units if u.level == "article"),
            "part": sum(1 for u in units if u.level == "part"),
            "point": sum(1 for u in units if u.level == "point"),
        },
        "article_status": {
            "active": sum(not article_is_repealed(art) for art in articles),
            "repealed": sum(article_is_repealed(art) for art in articles),
            "empty": len(empty_articles),
            "active_article_only": sum(
                not art.parts and bool(article_body(art)) and not article_is_repealed(art)
                for art in articles
            ),
        },
        "chunks": len(chunks),
        "chunking": {
            "article": sum(1 for c in chunks if c.chunking == "article"),
            "part": sum(1 for c in chunks if c.chunking == "part"),
            "point": sum(1 for c in chunks if c.chunking == "point"),
            "window": sum(1 for c in chunks if c.chunking == "window"),
        },
        "max_chunk": max_chunk,
        "scheme": chunking,
        "window_overlap": window_overlap,
        "title_prefix": title_prefix,
        "units_path": str(units_path),
        "chunks_path": str(chunks_path),
    }
    stats_name = (
        f"corpus_stats_m{max_chunk}.json"
        if chunking == "structural"
        else f"corpus_stats_window_m{max_chunk}.json"
    )
    (edition_dir / stats_name).write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    chunk_article_ids = {
        match.group(1)
        for chunk in chunks
        for norm_id in chunk.norm_ids
        if (match := re.search(r":art\.([0-9]+(?:\.\d+)?)", norm_id))
    }
    audit = {
        "edition_id": edition_id,
        "source_url": edition_meta.get("source_url"),
        "max_chunk": max_chunk,
        "article_records": len(articles),
        "active_articles": [art.number for art in articles if not article_is_repealed(art)],
        "repealed_articles": [
            {
                "article": art.number,
                "status_text": article_repeal_note(art),
            }
            for art in articles
            if article_is_repealed(art)
        ],
        "empty_articles": empty_articles,
        "active_article_only": [
            art.number
            for art in articles
            if not art.parts and bool(article_body(art)) and not article_is_repealed(art)
        ],
        "retrieval_articles": sorted(
            chunk_article_ids,
            key=lambda value: tuple(int(part) for part in value.split(".")),
        ),
    }
    audit_name = (
        f"corpus_article_audit_m{max_chunk}.json"
        if chunking == "structural"
        else f"corpus_article_audit_window_m{max_chunk}.json"
    )
    (edition_dir / audit_name).write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Собрать NormUnit и structural chunks из data/law/{edition_id}/"
    )
    parser.add_argument(
        "--edition-dir",
        type=Path,
        default=Path("data/law/2026-08-04"),
        help="Каталог редакции с blocks.jsonl и edition.json",
    )
    parser.add_argument(
        "--max-chunk",
        type=int,
        default=DEFAULT_MAX_CHUNK,
        help=f"Порог структурного чанка в символах (старт эксперимента: {DEFAULT_MAX_CHUNK})",
    )
    parser.add_argument("--window-overlap", type=int, default=DEFAULT_WINDOW_OVERLAP)
    parser.add_argument(
        "--chunking",
        choices=("structural", "window"),
        default="structural",
        help="A: structural hierarchy; B: fixed windows over the whole edition text",
    )
    parser.add_argument(
        "--refresh-blocks-from-raw",
        action="store_true",
        help="Повторно разобрать сохранённый raw/source.html перед сборкой корпуса",
    )
    parser.add_argument(
        "--title-prefix",
        action="store_true",
        help='Добавить заголовок статьи в Chunk.text: "{title}.\\n{body}"',
    )
    args = parser.parse_args(argv)

    if not (args.edition_dir / "blocks.jsonl").exists():
        print(f"нет blocks.jsonl в {args.edition_dir}", file=sys.stderr)
        return 1

    if args.refresh_blocks_from_raw:
        refresh_blocks_from_raw(args.edition_dir)

    stats = build_corpus(
        args.edition_dir,
        max_chunk=args.max_chunk,
        window_overlap=args.window_overlap,
        title_prefix=args.title_prefix,
        chunking=args.chunking,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
