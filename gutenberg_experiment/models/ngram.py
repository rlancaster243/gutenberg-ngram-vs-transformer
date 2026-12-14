"""Smoothed n-gram language model over tokenizer ids."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from gutenberg_experiment.util.memory import peak_rss_mib


@dataclass
class NGramConfig:
    order: int = 5
    discount: float = 0.75


class SmoothedNGram:
    """Modified Kneser-Ney style backing-off n-gram (up to order N)."""

    def __init__(self, order: int = 5, discount: float = 0.75):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        self.discount = discount
        # Plain dicts (not defaultdict): missing histories must back off, not allocate.
        self.counts: list[dict[tuple[int, ...], dict[int, int]]] = [dict() for _ in range(order)]
        self.continuation: dict[int, int] = {}

    def _bump(self, table: dict[tuple[int, ...], dict[int, int]], history: tuple[int, ...], token: int) -> None:
        row = table.get(history)
        if row is None:
            row = {}
            table[history] = row
        row[token] = row.get(token, 0) + 1

    def fit(self, token_ids: list[int]) -> None:
        order = self.order
        counts = self.counts
        continuation = self.continuation
        for i, token in enumerate(token_ids):
            if i > 0:
                continuation[token] = continuation.get(token, 0) + 1
            for o in range(1, order + 1):
                start = i - o + 1
                if start < 0:
                    continue
                history = tuple(token_ids[start:i])
                self._bump(counts[o - 1], history, token)

    def fit_corpus(self, sequences: list[list[int]]) -> None:
        for seq in sequences:
            self.fit(seq)

    def view_order(self, order: int) -> SmoothedNGram:
        """Read-only view sharing counts up to ``order`` (no refit)."""
        if order < 1 or order > self.order:
            raise ValueError(f"order must be in 1..{self.order}")
        view = SmoothedNGram(order=order, discount=self.discount)
        view.counts = self.counts[:order]
        view.continuation = self.continuation
        return view

    def _kn_prob(self, history: tuple[int, ...], token: int) -> float:
        o = len(history) + 1
        if o == 0:
            return 0.0
        idx = o - 1
        hc = self.counts[idx].get(history)
        if hc is None:
            return self._kn_prob(history[1:], token) if history else 1e-12
        total = sum(hc.values())
        c_tok = hc.get(token, 0)
        if total == 0:
            return self._kn_prob(history[1:], token) if history else 1e-12
        d = self.discount
        if c_tok > 0:
            p = max(c_tok - d, 0) / total
        else:
            p = 0.0
        lambda_ = (d * len(hc)) / total if total else 0.0
        backoff = self._kn_prob(history[1:], token) if len(history) > 0 else self._unigram(token)
        return p + lambda_ * backoff

    def _unigram(self, token: int) -> float:
        cont_total = sum(self.continuation.values())
        if cont_total == 0:
            return 1e-12
        return max(self.continuation.get(token, 0), 1) / cont_total

    def logprob(self, token: int, history: tuple[int, ...]) -> float:
        p = self._kn_prob(history[-(self.order - 1) :], token)
        return math.log(max(p, 1e-20))

    def per_token_nats(self, token_ids: list[int]) -> float:
        if len(token_ids) < 2:
            return 0.0
        order_m1 = self.order - 1
        nats = 0.0
        for i in range(1, len(token_ids)):
            history = tuple(token_ids[max(0, i - order_m1) : i])
            nats -= self.logprob(token_ids[i], history)
        return nats / (len(token_ids) - 1)

    def corpus_per_token_nats(self, sequences: list[list[int]]) -> float:
        total = 0.0
        n = 0
        per_seq = self.per_token_nats
        for seq in sequences:
            if len(seq) < 2:
                continue
            total += per_seq(seq) * (len(seq) - 1)
            n += len(seq) - 1
        return total / max(n, 1)


def fit_max_order_corpus(
    train_seqs: list[list[int]],
    *,
    max_order: int = 7,
) -> SmoothedNGram:
    model = SmoothedNGram(order=max_order)
    model.fit_corpus(train_seqs)
    return model


def tune_ngram_order(
    orders: list[int],
    train_seqs: list[list[int]],
    val_seqs: list[list[int]],
    *,
    prefitted: SmoothedNGram | None = None,
) -> tuple[NGramConfig, SmoothedNGram]:
    max_order = max(orders)
    full = prefitted if prefitted is not None else fit_max_order_corpus(train_seqs, max_order=max_order)
    if full.order < max_order:
        raise ValueError("prefitted model order is lower than max(orders)")
    best_order = orders[0]
    best_loss = float("inf")
    for o in orders:
        model = full.view_order(o)
        loss = model.corpus_per_token_nats(val_seqs)
        if loss < best_loss:
            best_loss = loss
            best_order = o
    return NGramConfig(order=best_order), full.view_order(best_order)


def measure_fit_tune_peak_rss_mb(
    train_seqs: list[list[int]],
    val_seqs: list[list[int]],
    *,
    orders: list[int] | None = None,
) -> tuple[float, float]:
    """Return (peak_rss_mib, wall_seconds) for fit + order tune on given token sequences."""
    orders = orders or [3, 4, 5, 6, 7]
    t0 = time.perf_counter()
    peak = peak_rss_mib()
    full = fit_max_order_corpus(train_seqs, max_order=max(orders))
    peak = max(peak, peak_rss_mib())
    tune_ngram_order(orders, train_seqs, val_seqs, prefitted=full)
    peak = max(peak, peak_rss_mib())
    return peak, time.perf_counter() - t0


def fit_tune_with_peak_rss(
    train_seqs: list[list[int]],
    val_seqs: list[list[int]],
    *,
    orders: list[int] | None = None,
    on_complete: Callable[[float, float], None] | None = None,
) -> tuple[NGramConfig, SmoothedNGram, float]:
    """Fit, tune order, and return (config, model, peak_rss_mib)."""
    orders = orders or [3, 4, 5, 6, 7]
    t0 = time.perf_counter()
    peak = peak_rss_mib()
    full = fit_max_order_corpus(train_seqs, max_order=max(orders))
    peak = max(peak, peak_rss_mib())
    cfg, model = tune_ngram_order(orders, train_seqs, val_seqs, prefitted=full)
    peak = max(peak, peak_rss_mib())
    wall = time.perf_counter() - t0
    if on_complete is not None:
        on_complete(peak, wall)
    return cfg, model, peak