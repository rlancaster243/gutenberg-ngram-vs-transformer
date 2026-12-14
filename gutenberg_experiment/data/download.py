"""Download ebooks via Project Gutenberg approved routes."""

from __future__ import annotations

import time
from urllib.parse import urlparse

import requests

from gutenberg_experiment.constants import DATA_DIR, GUTENBERG_CACHE_URL, GUTENBERG_FILES_URL, USER_AGENT

CORPUS_CACHE_DIR = DATA_DIR / "corpus_cached"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})


def _is_gutenberg_url(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return host.endswith("gutenberg.org")


def download_plain_text(gutenberg_id: int, polite_delay_s: float = 1.0) -> tuple[str, str]:
    """Return (text, source_url). Tries on-disk cache, then cache URL, then files mirror."""
    cached = CORPUS_CACHE_DIR / f"{gutenberg_id}.txt"
    if cached.is_file():
        return cached.read_text(encoding="utf-8"), f"file://{cached.resolve()}"

    urls = [
        GUTENBERG_CACHE_URL.format(gid=gutenberg_id),
        GUTENBERG_FILES_URL.format(gid=gutenberg_id),
    ]
    last_err: Exception | None = None
    for url in urls:
        if not _is_gutenberg_url(url):
            raise ValueError(f"Refusing non-Gutenberg URL: {url}")
        try:
            time.sleep(polite_delay_s)
            resp = SESSION.get(url, timeout=120)
            if resp.status_code == 200 and len(resp.text) > 500:
                resp.encoding = resp.apparent_encoding or "utf-8"
                return resp.text, url
        except Exception as e:  # noqa: BLE001 — collect and try next mirror
            last_err = e
    msg = f"Failed to download Gutenberg ebook {gutenberg_id}"
    if last_err:
        raise RuntimeError(msg) from last_err
    raise RuntimeError(msg)