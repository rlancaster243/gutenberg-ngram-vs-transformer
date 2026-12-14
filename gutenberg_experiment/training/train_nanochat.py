"""Train vendored nanochat GPT with the same wall/token caps as the Transformer arm."""

from __future__ import annotations

import copy
import gc
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from gutenberg_experiment.constants import (
    MAX_SEQ_LEN,
    TRANSFORMER_MAX_TRAIN_TOKENS,
    TRANSFORMER_MAX_WALL_SECONDS,
)
from gutenberg_experiment.nanochat.model import NanochatBuildInfo, non_embedding_param_count
from gutenberg_experiment.tokenizer.nanochat_bpe import encode_corpus_nanochat
from gutenberg_experiment.training.dataset import infinite_batches


@dataclass
class NanochatTrainStats:
    tokens_processed: int
    steps: int
    wall_seconds: float
    best_val_nats: float
    stopped_reason: str
    stopping_cap: str


def _validation_nats(model, val_ids: list[int], device: torch.device, seq_len: int) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        pos = 0
        while pos + seq_len + 1 <= len(val_ids):
            chunk = val_ids[pos : pos + seq_len + 1]
            x = torch.tensor(chunk[:-1], device=device).unsqueeze(0)
            y = torch.tensor(chunk[1:], device=device).unsqueeze(0)
            loss = model(x, y)
            total += float(loss.item())
            count += 1
            pos += seq_len
    return total / max(count, 1)


def train_nanochat_gpt(
    model,
    build_info: NanochatBuildInfo,
    train_texts: list[str],
    val_texts: list[str],
    tokenizer,
    *,
    seed: int,
    device: torch.device,
    batch_size: int = 4,
    max_wall_seconds: float = TRANSFORMER_MAX_WALL_SECONDS,
    max_tokens: int = TRANSFORMER_MAX_TRAIN_TOKENS,
    on_step: Callable[[int, int, float], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    val_every: int = 50,
) -> tuple[object, NanochatTrainStats]:
    from gutenberg_experiment.nanochat import ensure_nanochat_importable

    ensure_nanochat_importable()
    from nanochat.hyperparams import B_REF, TARGET_PARAM_DATA_RATIO, batch_lr_scale, scaled_weight_decay
    from nanochat.hyperparams import D12_DEPTH, model_dims_from_depth

    if build_info.param_non_embedding != non_embedding_param_count(model):
        raise RuntimeError("model param count drift")

    torch.manual_seed(seed)
    model.to(device)
    seq_len = build_info.sequence_len
    tokens_per_step = batch_size * seq_len
    total_batch_size = tokens_per_step
    lr_scale = batch_lr_scale(total_batch_size, b_ref=B_REF)

    scaling = build_info.param_non_embedding
    from nanochat.gpt import GPT, GPTConfig

    d12_dims = model_dims_from_depth(D12_DEPTH)
    d12_cfg = GPTConfig(
        sequence_len=seq_len,
        vocab_size=build_info.vocab_size,
        n_layer=D12_DEPTH,
        n_head=d12_dims.num_heads,
        n_kv_head=d12_dims.num_heads,
        n_embd=d12_dims.model_dim,
        window_pattern=build_info.window_pattern,
    )
    d12_ref_model = GPT(d12_cfg)
    d12_scaling = (
        d12_ref_model.num_scaling_params()["transformer_matrices"]
        + d12_ref_model.num_scaling_params()["lm_head"]
        + d12_ref_model.num_scaling_params()["scalars"]
    )
    del d12_ref_model
    gc.collect()
    d_ref_tokens = TARGET_PARAM_DATA_RATIO * d12_scaling
    target_tokens = TARGET_PARAM_DATA_RATIO * scaling
    wd_scaled = scaled_weight_decay(
        0.05,
        total_batch_size=total_batch_size,
        target_tokens=target_tokens,
        d_ref_tokens=d_ref_tokens,
    )

    optimizer = model.setup_optimizer(
        unembedding_lr=0.008 * lr_scale,
        embedding_lr=0.3 * lr_scale,
        scalar_lr=0.5 * lr_scale,
        matrix_lr=0.02 * lr_scale,
        weight_decay=wd_scaled,
    )

    if on_stage is not None:
        on_stage("nanochat_encode")
    train_ids = encode_corpus_nanochat(tokenizer, train_texts)
    val_ids = encode_corpus_nanochat(tokenizer, val_texts)

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    tokens_processed = 0
    steps = 0
    start = time.monotonic()
    stopped_reason = "token_budget"
    stopping_cap = f"min({int(max_wall_seconds)}s wall, {max_tokens} tokens)"

    if on_stage is not None:
        on_stage("nanochat_train")
    batch_iter = infinite_batches(train_ids, batch_size=batch_size, seq_len=seq_len, seed=seed)
    model.train()
    while tokens_processed < max_tokens:
        if time.monotonic() - start >= max_wall_seconds:
            stopped_reason = "wall_clock"
            break
        x, y = next(batch_iter)
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tokens_processed += x.numel()
        steps += 1
        if on_step is not None:
            on_step(steps, tokens_processed, float(loss.item()))
        if steps % val_every == 0:
            if on_stage is not None:
                on_stage("nanochat_val")
            val_nats = _validation_nats(model, val_ids, device, seq_len)
            if val_nats < best_val:
                best_val = val_nats
                best_state = copy.deepcopy(model.state_dict())
            model.train()

    model.load_state_dict(best_state)
    wall = time.monotonic() - start
    return model, NanochatTrainStats(
        tokens_processed=tokens_processed,
        steps=steps,
        wall_seconds=wall,
        best_val_nats=best_val,
        stopped_reason=stopped_reason,
        stopping_cap=stopping_cap,
    )