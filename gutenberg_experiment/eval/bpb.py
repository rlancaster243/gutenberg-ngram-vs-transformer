"""Bits-per-byte metrics (nanochat loss_eval recipe, tokenizer-agnostic)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import torch


def token_bytes_table_huggingface(tokenizer, vocab_size: int) -> torch.Tensor:
    """Byte length per token id; 0 for special / unknown ids."""
    out = torch.zeros(vocab_size, dtype=torch.int64)
    for tok_id in range(vocab_size):
        piece = tokenizer.id_to_token(tok_id)
        if piece is None or piece.startswith("<") and piece.endswith(">"):
            out[tok_id] = 0
            continue
        try:
            out[tok_id] = len(piece.encode("utf-8"))
        except Exception:
            out[tok_id] = 0
    return out


def token_bytes_table_from_decoder(
    vocab_size: int,
    decode_bytes: Callable[[int], bytes],
    *,
    special_ids: set[int] | None = None,
) -> torch.Tensor:
    out = torch.zeros(vocab_size, dtype=torch.int64)
    special_ids = special_ids or set()
    for tok_id in range(vocab_size):
        if tok_id in special_ids:
            continue
        raw = decode_bytes(tok_id)
        if raw:
            out[tok_id] = len(raw)
    return out


def bits_per_byte_from_nats(
    total_nats: float,
    total_bytes: int,
) -> float:
    if total_bytes <= 0:
        return float("inf")
    return total_nats / (math.log(2) * total_bytes)


@torch.no_grad()
def bpb_on_shifted_batch(
    model,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    token_bytes: torch.Tensor,
    *,
    device: torch.device,
    ignore_index: int = -100,
) -> tuple[float, int]:
    """Sum nats weighted by target byte length (matches nanochat loss_eval)."""
    model.eval()
    x = input_ids.to(device)
    y = target_ids.to(device)
    tb = token_bytes.to(device)
    logits = model(x)
    if y.shape != x.shape:
        raise ValueError("target_ids must match input_ids shape")
    flat_y = y.reshape(-1)
    if logits.ndim == 3:
        loss2d = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            x[:, 1:].reshape(-1),
            ignore_index=ignore_index,
            reduction="none",
        )
        flat_y = x[:, 1:].reshape(-1)
    else:
        loss2d = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            flat_y,
            ignore_index=ignore_index,
            reduction="none",
        )
    valid = flat_y >= 0
    if ignore_index != -100:
        valid = valid & (flat_y != ignore_index)
    y_safe = torch.where(valid, flat_y, torch.zeros_like(flat_y))
    nbytes = torch.where(valid, tb[y_safe], torch.zeros_like(flat_y))
    total_nats = (loss2d * (nbytes > 0)).sum().item()
    total_bytes = int(nbytes.sum().item())
    return total_nats, total_bytes


@torch.no_grad()
def bpb_gpt_model(
    model,
    targets,
    token_bytes: torch.Tensor,
    device: torch.device,
) -> float:
    """BPB for vendored nanochat GPT (uses model forward with targets)."""
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    tb = token_bytes.to(device)
    for row in range(targets.input_ids.size(0)):
        x = targets.input_ids[row : row + 1].to(device)
        y = x.clone()
        y[:, :-1] = x[:, 1:]
        y[:, -1] = -1
        loss2d = model(x, y, loss_reduction="none")
        flat_y = y.view(-1)
        valid = flat_y >= 0
        y_safe = torch.where(valid, flat_y, torch.zeros_like(flat_y))
        nbytes = torch.where(valid, tb[y_safe], torch.zeros_like(flat_y))
        total_nats += (loss2d.view(-1) * (nbytes > 0)).sum().item()
        total_bytes += int(nbytes.sum().item())
    return bits_per_byte_from_nats(total_nats, total_bytes)


def bpb_ngram_on_targets(model, targets, token_bytes: torch.Tensor) -> float:
    total_nats = 0.0
    total_bytes = 0
    tb = token_bytes
    for row in range(targets.input_ids.size(0)):
        ids = targets.input_ids[row].tolist()
        for i in range(1, len(ids)):
            history = tuple(ids[max(0, i - (model.order - 1)) : i])
            tok = ids[i]
            nbytes = int(tb[tok].item())
            if nbytes <= 0:
                continue
            total_nats -= model.logprob(tok, history)
            total_bytes += nbytes
    return bits_per_byte_from_nats(total_nats, total_bytes)


def batched_bpb_from_batches(
    model,
    batches: Iterator[tuple[torch.Tensor, torch.Tensor]],
    token_bytes: torch.Tensor,
    *,
    device: torch.device,
    steps: int,
    use_gpt_forward: bool = False,
) -> float:
    ensure = token_bytes.to(device)
    total_nats = 0.0
    total_bytes = 0
    for _ in range(steps):
        x, y = next(batches)
        x, y = x.to(device), y.to(device)
        if use_gpt_forward:
            loss2d = model(x, y, loss_reduction="none")
            flat_y = y.view(-1)
        else:
            logits = model(x)
            loss2d = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(y.shape)
            flat_y = y.view(-1)
        valid = flat_y >= 0
        y_safe = torch.where(valid, flat_y, torch.zeros_like(flat_y))
        nbytes = torch.where(valid, ensure[y_safe], torch.zeros_like(flat_y))
        total_nats += (loss2d.view(-1) * (nbytes > 0)).sum().item()
        total_bytes += int(nbytes.sum().item())
    return bits_per_byte_from_nats(total_nats, total_bytes)