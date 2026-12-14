"""Train causal Transformer with wall-clock and token budgets."""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass
from typing import Callable

import torch
from torch import optim

from gutenberg_experiment.constants import (
    MAX_SEQ_LEN,
    TRANSFORMER_MAX_TRAIN_TOKENS,
    TRANSFORMER_MAX_WALL_SECONDS,
)
from gutenberg_experiment.models.transformer import (
    CausalTransformerLM,
    TransformerConfig,
    cross_entropy_nats,
    default_config_for_budget,
)
from gutenberg_experiment.training.dataset import encode_corpus, infinite_batches


@dataclass
class TrainStats:
    tokens_processed: int
    steps: int
    wall_seconds: float
    best_val_nats: float
    stopped_reason: str
    last_train_loss_nats: float


def configure_torch_cpu_threads() -> None:
    n = int(os.environ.get("TORCH_NUM_THREADS", "2"))
    try:
        torch.set_num_threads(max(1, n))
        interop = max(1, min(2, n // 2 or 1))
        torch.set_num_interop_threads(interop)
    except RuntimeError:
        pass


def validation_loss(
    model: CausalTransformerLM,
    token_ids: list[int],
    device: torch.device,
    *,
    seq_len: int = MAX_SEQ_LEN,
    max_batches: int = 50,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        pos = 0
        batches = 0
        while pos + seq_len + 1 <= len(token_ids) and batches < max_batches:
            chunk = token_ids[pos : pos + seq_len + 1]
            inp = torch.tensor(chunk[:-1], device=device).unsqueeze(0)
            lab = torch.tensor(chunk[1:], device=device).unsqueeze(0)
            logits = model(inp)
            total += cross_entropy_nats(logits, lab).item()
            count += 1
            pos += seq_len
            batches += 1
    return total / max(count, 1)


def train_transformer(
    train_texts: list[str],
    val_texts: list[str],
    tokenizer,
    *,
    seed: int,
    device: torch.device,
    batch_size: int = 16,
    max_wall_seconds: float = TRANSFORMER_MAX_WALL_SECONDS,
    max_tokens: int = TRANSFORMER_MAX_TRAIN_TOKENS,
    cfg: TransformerConfig | None = None,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    seq_len: int = MAX_SEQ_LEN,
    on_step: Callable[[int, int, float], None] | None = None,
) -> tuple[CausalTransformerLM, TrainStats]:
    configure_torch_cpu_threads()
    torch.manual_seed(seed)
    cfg = cfg or default_config_for_budget()
    model = CausalTransformerLM(cfg).to(device)
    opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    if train_ids is None:
        train_ids = encode_corpus(tokenizer, train_texts)
    if val_ids is None:
        val_ids = encode_corpus(tokenizer, val_texts)

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    tokens_processed = 0
    steps = 0
    start = time.monotonic()
    stopped_reason = "budget"
    last_train_loss = 0.0

    batch_iter = infinite_batches(train_ids, batch_size=batch_size, seq_len=seq_len, seed=seed)
    while tokens_processed < max_tokens:
        if time.monotonic() - start >= max_wall_seconds:
            stopped_reason = "wall_clock"
            break
        inp, lab = next(batch_iter)
        inp = inp.to(device)
        lab = lab.to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(inp)
        loss = cross_entropy_nats(logits, lab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_processed += inp.numel()
        steps += 1
        last_train_loss = float(loss.item())
        if on_step is not None:
            on_step(steps, tokens_processed, last_train_loss)
        if steps % 100 == 0:
            val_nats = validation_loss(model, val_ids, device)
            if val_nats < best_val:
                best_val = val_nats
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    wall = time.monotonic() - start
    return model, TrainStats(
        tokens_processed=tokens_processed,
        steps=steps,
        wall_seconds=wall,
        best_val_nats=best_val,
        stopped_reason=stopped_reason,
        last_train_loss_nats=last_train_loss,
    )