"""Process memory helpers for run receipts."""

from __future__ import annotations

import resource


def peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if rss > 10_000_000:
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0