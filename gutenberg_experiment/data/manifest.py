"""Corpus manifest: frozen splits and content hashes."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from gutenberg_experiment.constants import CATALOG_HEADERS_PATH, CATALOG_PATH, MANIFEST_PATH
from gutenberg_experiment.data.clean import strip_gutenberg_boilerplate
from gutenberg_experiment.data.download import download_plain_text

Split = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class BookEntry:
    gutenberg_id: int
    title: str
    author: str
    split: Split
    source_url: str
    rights_status: str
    sha256_cleaned: str
    char_count: int


@dataclass
class CorpusManifest:
    version: int
    created_at: str
    catalog_path: str
    books: list[BookEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "created_at": self.created_at,
            "catalog_path": self.catalog_path,
            "books": [asdict(b) for b in self.books],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CorpusManifest:
        books = [BookEntry(**b) for b in data["books"]]
        return cls(
            version=int(data["version"]),
            created_at=str(data["created_at"]),
            catalog_path=str(data["catalog_path"]),
            books=books,
        )

    def write(self, path: Path | None = None) -> Path:
        p = path or MANIFEST_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | None = None) -> CorpusManifest:
        p = path or MANIFEST_PATH
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def file_hash(self, path: Path | None = None) -> str:
        """SHA-256 of canonical on-disk manifest bytes."""
        p = path or MANIFEST_PATH
        return hashlib.sha256(p.read_bytes()).hexdigest()


def load_catalog(path: Path | None = None) -> list[dict[str, Any]]:
    p = path or CATALOG_PATH
    catalog = json.loads(p.read_text(encoding="utf-8"))
    return catalog["books"]


def load_catalog_header_fixture(path: Path | None = None) -> dict[int, dict[str, str]]:
    p = path or CATALOG_HEADERS_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Missing catalog header fixture: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return {int(k): v for k, v in data["books"].items()}


def _author_surnames(name: str) -> set[str]:
    """Extract comparable surname tokens from catalog or PG author strings."""
    name = name.strip()
    if not name:
        return set()
    if "," in name:
        family = name.split(",", 1)[0]
        tokens = family.replace(".", " ").split()
        surnames = {t.lower() for t in tokens if len(t) > 1 and t.isalpha()}
        return surnames or {family.strip().lower()}
    parts = [p for p in re.split(r"\s+", name.replace(".", " ")) if p]
    if not parts:
        return set()
    if len(parts) >= 2 and parts[-2].lower() in {"van", "von", "de", "du", "di"}:
        return {f"{parts[-2]} {parts[-1]}".lower()}
    return {parts[-1].lower()}


def _authors_compatible(catalog_author: str, pinned_pg_author: str, header_author_line: str) -> bool:
    header_value = header_author_line.split(":", 1)[1].strip() if ":" in header_author_line else ""
    catalog_surnames = _author_surnames(catalog_author)
    pg_surnames = _author_surnames(pinned_pg_author) | _author_surnames(header_value)
    if not catalog_surnames:
        return False
    return bool(catalog_surnames & pg_surnames)


def _title_compatible(catalog_title: str, pinned_pg_title: str, header_title_line: str) -> bool:
    header_value = header_title_line.split(":", 1)[1].strip() if ":" in header_title_line else ""
    a = catalog_title.strip().lower()
    for candidate in (pinned_pg_title, header_value):
        b = candidate.strip().lower()
        if not b:
            continue
        if a in b or b in a:
            return True
        if a.split(":")[0] in b or b.split(";")[0].strip() in a:
            return True
    return False


def validate_catalog(
    books: list[dict[str, Any]],
    *,
    expected_splits: dict[str, int] | None = None,
    header_fixture: dict[int, dict[str, str]] | None = None,
) -> None:
    expected_splits = expected_splits or {"train": 20, "validation": 5, "test": 5}
    splits = {"train": 0, "validation": 0, "test": 0}
    seen_ids: set[int] = set()
    seen_titles: set[str] = set()
    for b in books:
        gid = int(b["gutenberg_id"])
        if gid in seen_ids:
            raise ValueError(f"Duplicate gutenberg_id in catalog: {gid}")
        seen_ids.add(gid)
        title_key = b["title"].strip().lower()
        if title_key in seen_titles:
            raise ValueError(f"Duplicate title (alternate edition risk): {b['title']}")
        seen_titles.add(title_key)
        split = b["split"]
        if split not in splits:
            raise ValueError(f"Invalid split: {split}")
        splits[split] += 1
    if splits != expected_splits:
        raise ValueError(f"Expected split counts {expected_splits}, got {splits}")

    author_split: dict[str, str] = {}
    for b in books:
        author = str(b["author"]).strip()
        split = str(b["split"])
        prev = author_split.get(author)
        if prev is not None and prev != split:
            raise ValueError(
                f"author-disjoint violation: {author!r} appears in both {prev!r} and {split!r}"
            )
        author_split[author] = split

    headers = header_fixture
    if headers is None and expected_splits == {"train": 20, "validation": 5, "test": 5}:
        headers = load_catalog_header_fixture()
    if headers is not None:
        for b in books:
            gid = int(b["gutenberg_id"])
            pinned = headers.get(gid)
            if pinned is None:
                raise ValueError(f"Catalog gutenberg_id={gid} missing from header verification fixture")
            if not _authors_compatible(
                str(b["author"]),
                pinned["author"],
                pinned["header_author_line"],
            ):
                raise ValueError(
                    f"Author mismatch for gutenberg_id={gid}: catalog {b['author']!r} "
                    f"vs pinned {pinned['author']!r} ({pinned['header_author_line']})"
                )
            if not _title_compatible(str(b["title"]), pinned["title"], pinned["header_title_line"]):
                raise ValueError(
                    f"Title mismatch for gutenberg_id={gid}: catalog {b['title']!r} "
                    f"vs pinned {pinned['title']!r} ({pinned['header_title_line']})"
                )


def build_manifest(
    *,
    catalog_path: Path | None = None,
    out_path: Path | None = None,
    use_network: bool = True,
    text_by_id: dict[int, str] | None = None,
) -> CorpusManifest:
    books_meta = load_catalog(catalog_path)
    catalog_full = json.loads((catalog_path or CATALOG_PATH).read_text(encoding="utf-8"))
    expected = None
    if "expected_splits" in catalog_full:
        expected = catalog_full["expected_splits"]
    elif len(books_meta) == 3:
        expected = {"train": 2, "validation": 1, "test": 0}
    validate_catalog(books_meta, expected_splits=expected)
    rights = json.loads((catalog_path or CATALOG_PATH).read_text())["rights"]
    entries: list[BookEntry] = []
    for b in books_meta:
        gid = int(b["gutenberg_id"])
        if text_by_id and gid in text_by_id:
            raw = text_by_id[gid]
            source_url = "fixture://inline"
        elif use_network:
            raw, source_url = download_plain_text(gid)
        else:
            raise ValueError(f"No text provided for gutenberg_id={gid} and use_network=False")
        cleaned = strip_gutenberg_boilerplate(raw)
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        entries.append(
            BookEntry(
                gutenberg_id=gid,
                title=b["title"],
                author=b["author"],
                split=b["split"],
                source_url=source_url,
                rights_status=rights,
                sha256_cleaned=digest,
                char_count=len(cleaned),
            )
        )
    manifest = CorpusManifest(
        version=1,
        created_at=datetime.now(timezone.utc).isoformat(),
        catalog_path=str((catalog_path or CATALOG_PATH).relative_to(MANIFEST_PATH.parent.parent)),
        books=entries,
    )
    manifest.write(out_path)
    return manifest