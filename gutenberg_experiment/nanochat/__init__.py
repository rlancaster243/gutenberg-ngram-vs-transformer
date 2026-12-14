"""Nanochat arm integration (vendored upstream under third_party/nanochat)."""

from __future__ import annotations

import sys
from pathlib import Path

_VENDOR_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "nanochat"
_PIN = "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"


def ensure_nanochat_importable() -> None:
    vendor = str(_VENDOR_ROOT)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)


def nanochat_pin() -> str:
    return _PIN