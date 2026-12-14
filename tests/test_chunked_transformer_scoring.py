"""Chunked transformer scoring equivalence and memory bounds."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import torch

from gutenberg_experiment.eval.score import (
    score_transformer_batched,
    score_transformer_batched_full,
)
from gutenberg_experiment.eval.targets import build_scoring_windows
from gutenberg_experiment.models.transformer import CausalTransformerLM, TransformerConfig

ROOT = Path(__file__).resolve().parents[1]


def _tiny_model(vocab: int = 400) -> CausalTransformerLM:
    cfg = TransformerConfig(
        vocab_size=vocab,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
        max_seq_len=64,
    )
    model = CausalTransformerLM(cfg)
    model.eval()
    return model


def test_chunked_matches_full_batch_nats_per_token():
    ids = [(i * 7 + 13) % 350 for i in range(900)]
    targets = build_scoring_windows(ids, book_id=99, max_len=64)
    device = torch.device("cpu")
    model = _tiny_model(vocab=400)
    full = score_transformer_batched_full(model, targets, device)
    for chunk_rows in (1, 3, 7, 64):
        chunked = score_transformer_batched(model, targets, device, chunk_rows=chunk_rows)
        assert abs(chunked - full) < 1e-6, f"chunk_rows={chunk_rows} full={full} chunked={chunked}"


def test_chunked_scoring_peak_memory_bounded_subprocess():
    script = textwrap.dedent(
        """
        import gc
        from gutenberg_experiment.eval.score import score_transformer_batched
        from gutenberg_experiment.eval.targets import build_scoring_windows
        from gutenberg_experiment.models.transformer import CausalTransformerLM, TransformerConfig
        from gutenberg_experiment.util.memory import peak_rss_mib
        import torch

        vocab = 512
        cfg = TransformerConfig(
            vocab_size=vocab,
            d_model=48,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            max_seq_len=256,
        )
        model = CausalTransformerLM(cfg)
        model.eval()
        # ~2048 rows if left unchunked would require multi-GB logits at vocab 512.
        ids = [(i * 11) % vocab for i in range(256 * 2048)]
        targets = build_scoring_windows(ids, book_id=1, max_len=256)
        gc.collect()
        _ = score_transformer_batched(model, targets, torch.device("cpu"), chunk_rows=4)
        peak = peak_rss_mib()
        # Full-batch logits for this book would be ~4+ GiB; chunked should stay well under.
        if peak > 2048.0:
            raise SystemExit(f"peak RSS too high: {peak:.1f} MiB")
        print(f"peak_rss_mib={peak:.1f}")
        """
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "peak_rss_mib=" in proc.stdout