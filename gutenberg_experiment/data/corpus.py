"""Load cleaned corpus text keyed by manifest entries."""

from __future__ import annotations

from pathlib import Path

from gutenberg_experiment.data.clean import strip_gutenberg_boilerplate
from gutenberg_experiment.data.download import download_plain_text
from gutenberg_experiment.data.manifest import BookEntry, CorpusManifest, Split


def fetch_cleaned_text(entry: BookEntry, *, fixture_dir: Path | None = None) -> str:
    if fixture_dir is not None:
        p = fixture_dir / f"{entry.gutenberg_id}.txt"
        if p.exists():
            raw = p.read_text(encoding="utf-8")
            return strip_gutenberg_boilerplate(raw)
    raw, _ = download_plain_text(entry.gutenberg_id)
    cleaned = strip_gutenberg_boilerplate(raw)
    digest = __import__("hashlib").sha256(cleaned.encode("utf-8")).hexdigest()
    if digest != entry.sha256_cleaned:
        raise ValueError(
            f"Cleaned text hash mismatch for gutenberg_id={entry.gutenberg_id}; "
            "refuse to train on altered corpus."
        )
    return cleaned


def texts_for_split(
    manifest: CorpusManifest,
    split: Split,
    *,
    fixture_dir: Path | None = None,
) -> list[tuple[BookEntry, str]]:
    out: list[tuple[BookEntry, str]] = []
    for entry in manifest.books:
        if entry.split != split:
            continue
        out.append((entry, fetch_cleaned_text(entry, fixture_dir=fixture_dir)))
    return out