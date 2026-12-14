"""Chunked shifted-CE scoring: numeric match and bounded memory."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import torch

from gutenberg_experiment.eval.bpb import bits_per_byte_from_nats
from gutenberg_experiment.eval.score import (
    score_book_with_optional_models,
    score_shifted_ce_chunked,
    score_shifted_ce_full,
)
from gutenberg_experiment.eval.targets import build_scoring_windows
from gutenberg_experiment.models.transformer import CausalTransformerLM, TransformerConfig
from gutenberg_experiment.nanochat import ensure_nanochat_importable

ensure_nanochat_importable()
from nanochat.gpt import GPT, GPTConfig  # noqa: E402
from nanochat.hyperparams import model_dims_from_depth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _tiny_transformer(vocab: int, max_seq_len: int) -> CausalTransformerLM:
    cfg = TransformerConfig(
        vocab_size=vocab,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
        max_seq_len=max_seq_len,
    )
    model = CausalTransformerLM(cfg)
    model.eval()
    return model


def _tiny_gpt(vocab: int, sequence_len: int) -> GPT:
    depth = 1
    dims = model_dims_from_depth(depth, aspect_ratio=32, head_dim=32)
    cfg = GPTConfig(
        sequence_len=sequence_len,
        vocab_size=vocab,
        n_layer=depth,
        n_head=dims.num_heads,
        n_kv_head=dims.num_heads,
        n_embd=dims.model_dim,
        window_pattern="L",
    )
    model = GPT(cfg)
    model.init_weights()
    model.eval()
    return model


def test_chunked_shifted_ce_nats_match_unchunked():
    vocab = 64
    max_len = 32
    n_rows = 20
    ids = [(i * 7 + 3) % (vocab - 1) for i in range(max_len * n_rows)]
    targets = build_scoring_windows(ids, book_id=7, max_len=max_len)
    token_bytes = torch.arange(vocab, dtype=torch.int64) % 5
    device = torch.device("cpu")
    models = (
        _tiny_transformer(vocab, max_len),
        _tiny_gpt(vocab, max_len),
    )
    for model in models:
        torch.manual_seed(0)
        full = score_shifted_ce_full(model, targets, token_bytes, device)
        for chunk_rows in (1, 3, 8, 64):
            chunked = score_shifted_ce_chunked(
                model, targets, token_bytes, device, chunk_rows=chunk_rows
            )
            assert math.isclose(
                chunked.mean_nats, full.mean_nats, rel_tol=1e-6, abs_tol=1e-5
            ), (
                f"{type(model).__name__} chunk_rows={chunk_rows} "
                f"mean full={full.mean_nats} chunked={chunked.mean_nats}"
            )
            # Chunked Python sums of fp32 CE differ from one kernel reduction
            # by ~1 ULP of the total (~1e-4 at 2e3 nats).
            assert math.isclose(
                chunked.total_nats, full.total_nats, rel_tol=1e-5, abs_tol=1e-3
            ), (
                f"{type(model).__name__} chunk_rows={chunk_rows} "
                f"total_nats full={full.total_nats} chunked={chunked.total_nats}"
            )
            assert chunked.total_bytes == full.total_bytes

        book = score_book_with_optional_models(
            entry_id=7,
            main_targets=targets,
            main_token_bytes=token_bytes,
            ngram=None,
            transformer_model=model if isinstance(model, CausalTransformerLM) else None,
            nanochat_model=None if isinstance(model, CausalTransformerLM) else model,
            nanochat_targets=None if isinstance(model, CausalTransformerLM) else targets,
            nanochat_token_bytes=None if isinstance(model, CausalTransformerLM) else token_bytes,
            device=device,
        )
        if isinstance(model, CausalTransformerLM):
            expected_bpb = bits_per_byte_from_nats(full.total_nats, full.total_bytes)
            assert book.transformer_bpb is not None
            assert math.isclose(book.transformer_bpb, expected_bpb, rel_tol=1e-5, abs_tol=1e-5)
        else:
            assert book.nanochat_nats_per_token is not None
            assert math.isclose(
                book.nanochat_nats_per_token, full.mean_nats, rel_tol=1e-5, abs_tol=1e-5
            )


def test_score_book_peak_memory_bounded():
    script = textwrap.dedent(
        """
        import gc
        import torch
        from gutenberg_experiment.eval.score import score_book_with_optional_models
        from gutenberg_experiment.eval.targets import build_scoring_windows
        from gutenberg_experiment.models.transformer import CausalTransformerLM, TransformerConfig
        from gutenberg_experiment.util.memory import peak_rss_mib

        vocab = 1024
        max_len = 256
        n_rows = 1024
        cfg = TransformerConfig(
            vocab_size=vocab,
            d_model=32,
            n_heads=2,
            n_layers=1,
            d_ff=64,
            max_seq_len=max_len,
        )
        model = CausalTransformerLM(cfg)
        model.eval()
        ids = [(i * 11) % vocab for i in range(max_len * n_rows)]
        targets = build_scoring_windows(ids, book_id=1, max_len=max_len)
        token_bytes = torch.ones(vocab, dtype=torch.int64)
        gc.collect()
        score_book_with_optional_models(
            entry_id=1,
            main_targets=targets,
            main_token_bytes=token_bytes,
            ngram=None,
            transformer_model=model,
            nanochat_model=None,
            nanochat_targets=None,
            nanochat_token_bytes=None,
            device=torch.device("cpu"),
        )
        peak = peak_rss_mib()
        # Unchunked logits for 1024 x 256 x 1024 fp32 with ~3 copies is ~3.2 GiB.
        if peak > 2048.0:
            raise SystemExit(f"peak RSS too high: {peak:.1f} MiB")
        print(f"peak_rss_mib={peak:.1f}")

        if torch.cuda.is_available():
            device = torch.device("cuda")
            model = model.to(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            score_book_with_optional_models(
                entry_id=1,
                main_targets=targets,
                main_token_bytes=token_bytes,
                ngram=None,
                transformer_model=model,
                nanochat_model=None,
                nanochat_targets=None,
                nanochat_token_bytes=None,
                device=device,
            )
            peak_cuda = torch.cuda.max_memory_allocated(device)
            limit = 256 * 1024 * 1024
            if peak_cuda > limit:
                raise SystemExit(
                    f"peak CUDA memory too high: {peak_cuda} bytes (limit {limit})"
                )
            print(f"peak_cuda_bytes={peak_cuda}")
            print("cuda_checked=1")
        else:
            print("cuda_checked=0")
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
    if torch.cuda.is_available():
        assert "cuda_checked=1" in proc.stdout
        assert "peak_cuda_bytes=" in proc.stdout
    else:
        assert "cuda_checked=0" in proc.stdout
