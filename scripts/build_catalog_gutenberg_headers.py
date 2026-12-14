#!/usr/bin/env python3
"""Parse Firecrawl scrape JSON for PG ebook pages and plaintext headers."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "fixtures" / "catalog_gutenberg_headers.json"

CATALOG_IDS = [
    1342, 84, 2701, 74, 11, 829, 98, 1400, 345, 1184, 5200, 2554, 135, 2600, 1260, 768, 33901,
    174, 43, 120, 215, 2814, 131, 408, 82, 6133, 2852, 16389, 514, 35,
]

LINK_TEXT_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
TABLE_ROW_RE = re.compile(r"^\|\s*(Author|Title)\s*\|\s*(.+?)\s*\|\s*$", re.MULTILINE)
H1_RE = re.compile(r"^#\s+(.+?)\s+by\s+(.+?)\s*$", re.MULTILINE)
HEADER_LINE_RE = re.compile(r"^(Title|Author):\s*(.+?)\s*$", re.MULTILINE)


def _strip_link_markdown(cell: str) -> str:
    cell = cell.strip()
    m = LINK_TEXT_RE.search(cell)
    if m:
        return m.group(1).strip()
    cell = re.sub(r"<br\s*/?>", " ", cell, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cell).strip()


def parse_ebook_markdown(md: str) -> tuple[str | None, str | None]:
    authors: list[str] = []
    title: str | None = None
    for label, cell in TABLE_ROW_RE.findall(md):
        if label == "Author":
            authors.append(_strip_link_markdown(cell))
        elif label == "Title" and title is None:
            title = _strip_link_markdown(cell)
    author = "; ".join(authors) if authors else None
    if title is None or author is None:
        m = H1_RE.search(md)
        if m:
            title = title or m.group(1).strip()
            author = author or m.group(2).strip()
    return title, author


def parse_txt_markdown(md: str, *, max_chars: int = 4000) -> tuple[str | None, str | None]:
    snippet = md[:max_chars]
    snippet = snippet.replace("\r\n", "\n").replace("\r", "\n")
    header_title: str | None = None
    header_author: str | None = None
    for label, value in HEADER_LINE_RE.findall(snippet):
        if label == "Title" and header_title is None:
            header_title = f"Title: {value.strip()}"
        elif label == "Author" and header_author is None:
            header_author = f"Author: {value.strip()}"
    return header_title, header_author


def load_scrape_markdown(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    md = data.get("markdown") or data.get("data", {}).get("markdown")
    if not md:
        raise ValueError(f"no markdown in {path}")
    return md


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} EBOOK_SCRAPE_DIR TXT_SCRAPE_DIR", file=sys.stderr)
        return 1
    ebook_dir = Path(sys.argv[1])
    txt_dir = Path(sys.argv[2])

    books: dict[str, dict[str, str]] = {}
    for gid in CATALOG_IDS:
        key = str(gid)
        ebook_path = ebook_dir / f"{gid}.json"
        txt_path = txt_dir / f"{gid}.json"
        if not ebook_path.is_file():
            print(f"missing ebook scrape: {ebook_path}", file=sys.stderr)
            return 1
        if not txt_path.is_file():
            print(f"missing txt scrape: {txt_path}", file=sys.stderr)
            return 1
        title, author = parse_ebook_markdown(load_scrape_markdown(ebook_path))
        header_title_line, header_author_line = parse_txt_markdown(load_scrape_markdown(txt_path))
        if not title or not author:
            print(f"failed ebook parse for {gid}", file=sys.stderr)
            return 1
        if not header_title_line or not header_author_line:
            print(f"failed txt header parse for {gid}", file=sys.stderr)
            return 1
        books[key] = {
            "title": title,
            "author": author,
            "header_title_line": header_title_line,
            "header_author_line": header_author_line,
        }

    payload = {
        "version": 1,
        "source": "Project Gutenberg plaintext headers and ebook pages",
        "books": books,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())