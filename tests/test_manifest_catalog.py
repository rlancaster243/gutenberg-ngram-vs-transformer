import json
from pathlib import Path

from gutenberg_experiment.data.manifest import load_catalog, validate_catalog


def test_catalog_split_counts():
    root = Path(__file__).resolve().parents[1]
    books = load_catalog(root / "data" / "book_catalog.json")
    validate_catalog(books)


def test_canary_catalog_splits():
    root = Path(__file__).resolve().parents[1]
    catalog = json.loads((root / "data" / "canary_catalog.json").read_text())
    validate_catalog(catalog["books"], expected_splits=catalog["expected_splits"])