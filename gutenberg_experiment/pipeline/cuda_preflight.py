"""CUDA memory preflight: score the longest test book before training."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from gutenberg_experiment.pipeline.receipt import write_abort_receipt

from gutenberg_experiment.constants import MAX_SEQ_LEN
from gutenberg_experiment.eval.bpb import token_bytes_table_huggingface
from gutenberg_experiment.eval.score import score_shifted_ce_chunked
from gutenberg_experiment.eval.targets import build_scoring_windows, tokenize_book
from gutenberg_experiment.models.transformer import CausalTransformerLM, default_config_for_budget

# Little Women — longest book on the v1 test split (data/book_catalog.json).
PREFLIGHT_GUTENBERG_ID = 514
CUDA_PREFLIGHT_LIMIT_BYTES = 4 * 1024 ** 3  # 4 GiB


def assert_cuda_memory_within_limit(
    bytes_used: int,
    *,
    limit: int = CUDA_PREFLIGHT_LIMIT_BYTES,
    arm: str | None = None,
) -> None:
    """Fail if peak CUDA allocation is above ``limit`` (equal is allowed)."""
    arm_tag = f" arm={arm}" if arm else ""
    print(
        f"CUDA_PREFLIGHT{arm_tag} max_memory_allocated={bytes_used} limit={limit}",
        flush=True,
    )
    if bytes_used > limit:
        arm_msg = f" for arm={arm}" if arm else ""
        raise MemoryError(
            f"CUDA preflight exceeded {limit} bytes{arm_msg} "
            f"(torch.cuda.max_memory_allocated={bytes_used})"
        )


def text_for_gutenberg_id(
    pairs: list[tuple[object, str]],
    gutenberg_id: int = PREFLIGHT_GUTENBERG_ID,
) -> str:
    for entry, text in pairs:
        gid = getattr(entry, "gutenberg_id", entry)
        if int(gid) == int(gutenberg_id):
            return text
    raise RuntimeError(
        f"CUDA preflight requires gutenberg_id={gutenberg_id} in the test split"
    )


def _measure_arm(
    *,
    arm: str,
    gutenberg_id: int,
    model: torch.nn.Module,
    targets: object,
    token_bytes: torch.Tensor,
    device: torch.device,
) -> int:
    model.eval()
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        score_shifted_ce_chunked(model, targets, token_bytes, device)
        used = int(torch.cuda.max_memory_allocated(device))
        print(
            f"CUDA_PREFLIGHT arm={arm} gutenberg_id={gutenberg_id} "
            f"max_memory_allocated={used}",
            flush=True,
        )
        return used
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_cuda_preflight(
    *,
    tokenizer,
    test_pairs: list[tuple[object, str]],
    device: torch.device,
    gutenberg_id: int = PREFLIGHT_GUTENBERG_ID,
    limit: int = CUDA_PREFLIGHT_LIMIT_BYTES,
) -> dict[str, int]:
    """Score book ``gutenberg_id`` with chunked shifted-CE on CUDA.

    Runs an untrained production-size Transformer and nanochat GPT so peak
    scoring memory is measured for both arms before training. Raises
    ``MemoryError`` if either arm's peak exceeds 4 GiB.
    """
    if device.type != "cuda":
        raise RuntimeError("CUDA preflight requires a CUDA device")

    text = text_for_gutenberg_id(test_pairs, gutenberg_id)
    ids = tokenize_book(tokenizer, text)
    targets = build_scoring_windows(ids, book_id=gutenberg_id, max_len=MAX_SEQ_LEN)
    token_bytes = token_bytes_table_huggingface(tokenizer, tokenizer.get_vocab_size())
    peaks: dict[str, int] = {}

    cfg = default_config_for_budget()
    transformer = CausalTransformerLM(cfg).to(device)
    peaks["transformer"] = _measure_arm(
        arm="transformer",
        gutenberg_id=gutenberg_id,
        model=transformer,
        targets=targets,
        token_bytes=token_bytes,
        device=device,
    )

    from gutenberg_experiment.nanochat.model import build_gpt_for_budget

    nanochat_model, _info = build_gpt_for_budget()
    nanochat_model = nanochat_model.to(device)
    peaks["nanochat"] = _measure_arm(
        arm="nanochat",
        gutenberg_id=gutenberg_id,
        model=nanochat_model,
        targets=targets,
        token_bytes=token_bytes,
        device=device,
    )

    for arm, used in peaks.items():
        assert_cuda_memory_within_limit(used, limit=limit, arm=arm)
    return peaks


def maybe_run_cuda_preflight(
    *,
    tokenizer,
    test_pairs: list[tuple[object, str]],
    device: torch.device,
    receipt_path: Path | None = None,
    abort_receipt_kwargs: dict[str, Any] | None = None,
) -> dict[str, int] | None:
    if device.type != "cuda":
        return None
    try:
        return run_cuda_preflight(tokenizer=tokenizer, test_pairs=test_pairs, device=device)
    except Exception as exc:
        if receipt_path is not None:
            write_abort_receipt(
                Path(receipt_path),
                reason=str(exc),
                **(abort_receipt_kwargs or {}),
            )
        raise
