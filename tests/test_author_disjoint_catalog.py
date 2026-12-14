"""Catalog author-disjoint split invariant."""

from pathlib import Path

from gutenberg_experiment.data.manifest import load_catalog, validate_catalog


def test_main_catalog_authors_disjoint_across_splits():
    root = Path(__file__).resolve().parents[1]
    books = load_catalog(root / "data" / "book_catalog.json")
    validate_catalog(books)


def test_shared_author_across_splits_fails():
    books = [
        {"gutenberg_id": 1, "title": "A", "author": "Same Author", "split": "train"},
        {"gutenberg_id": 2, "title": "B", "author": "Same Author", "split": "validation"},
    ]
    try:
        validate_catalog(books, expected_splits={"train": 1, "validation": 1, "test": 0})
    except ValueError as exc:
        assert "author-disjoint" in str(exc).lower() or "both" in str(exc)
    else:
        raise AssertionError("expected ValueError for shared author across splits")