"""Score Transformer, nanochat GPT, and n-gram on matched targets."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from gutenberg_experiment.eval.bpb import (
    bits_per_byte_from_nats,
    bpb_gpt_model,
    bpb_ngram_on_targets,
)
from gutenberg_experiment.eval.targets import ScoringTargets
from gutenberg_experiment.models.ngram import SmoothedNGram
from gutenberg_experiment.models.transformer import CausalTransformerLM, cross_entropy_nats


@dataclass
class BookScore:
    gutenberg_id: int
    transformer_nats_per_token: float | None = None
    ngram_nats_per_token: float | None = None
    nanochat_nats_per_token: float | None = None
    transformer_bpb: float | None = None
    ngram_bpb: float | None = None
    nanochat_bpb: float | None = None


# Forward-pass batch rows during test eval; keeps peak logits RAM ~O(chunk_rows * max_len * vocab).
_DEFAULT_SCORE_CHUNK_ROWS = 8


@dataclass(frozen=True)
class ShiftedCEScore:
    """Shifted next-token CE plus byte-weighted totals for BPB."""

    mean_nats: float
    total_nats: float
    total_bytes: int


def _shifted_token_ce(
    model: torch.nn.Module,
    inp: torch.Tensor,
    token_bytes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token CE on a device batch. Returns (loss2d, nbytes, valid), all 1-d."""
    logits = model(inp)
    loss2d = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        inp[:, 1:].reshape(-1),
        reduction="none",
    )
    del logits
    flat_y = inp[:, 1:].reshape(-1)
    valid = flat_y >= 0
    y_safe = torch.where(valid, flat_y, torch.zeros_like(flat_y))
    nbytes = torch.where(valid, token_bytes[y_safe], torch.zeros_like(flat_y))
    return loss2d, nbytes, valid


def _reduce_shifted_ce(
    loss2d: torch.Tensor,
    nbytes: torch.Tensor,
    valid: torch.Tensor,
) -> ShiftedCEScore:
    total_nats = float((loss2d * (nbytes > 0)).sum().item())
    total_bytes = int(nbytes.sum().item())
    mask = valid & (nbytes > 0)
    if mask.any():
        mean_nats = float(loss2d[mask].mean().item())
    else:
        mean_nats = float(loss2d.mean().item())
    return ShiftedCEScore(mean_nats=mean_nats, total_nats=total_nats, total_bytes=total_bytes)


def score_shifted_ce_full(
    model: torch.nn.Module,
    targets: ScoringTargets,
    token_bytes: torch.Tensor,
    device: torch.device,
) -> ShiftedCEScore:
    """Score all windows in one forward pass (high memory for long books)."""
    model.eval()
    inp = targets.input_ids.to(device)
    tb = token_bytes.to(device)
    with torch.no_grad():
        loss2d, nbytes, valid = _shifted_token_ce(model, inp, tb)
        return _reduce_shifted_ce(loss2d, nbytes, valid)


def score_shifted_ce_chunked(
    model: torch.nn.Module,
    targets: ScoringTargets,
    token_bytes: torch.Tensor,
    device: torch.device,
    *,
    chunk_rows: int = _DEFAULT_SCORE_CHUNK_ROWS,
) -> ShiftedCEScore:
    """Chunked shifted-CE; same mean nats and byte totals as :func:`score_shifted_ce_full`."""
    n_rows = targets.input_ids.size(0)
    if n_rows <= chunk_rows:
        return score_shifted_ce_full(model, targets, token_bytes, device)
    model.eval()
    inp_cpu = targets.input_ids
    tb = token_bytes.to(device)
    sum_masked_nats = 0.0
    count_masked = 0
    sum_all_nats = 0.0
    count_all = 0
    total_nats = 0.0
    total_bytes = 0
    with torch.no_grad():
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            inp = inp_cpu[start:end].to(device)
            loss2d, nbytes, valid = _shifted_token_ce(model, inp, tb)
            total_nats += float((loss2d * (nbytes > 0)).sum().item())
            total_bytes += int(nbytes.sum().item())
            mask = valid & (nbytes > 0)
            n_mask = int(mask.sum().item())
            if n_mask:
                sum_masked_nats += float(loss2d[mask].sum().item())
                count_masked += n_mask
            sum_all_nats += float(loss2d.sum().item())
            count_all += int(loss2d.numel())
            del loss2d, nbytes, valid, inp
    if count_masked > 0:
        mean_nats = sum_masked_nats / count_masked
    else:
        mean_nats = sum_all_nats / max(count_all, 1)
    return ShiftedCEScore(mean_nats=mean_nats, total_nats=total_nats, total_bytes=total_bytes)


def score_transformer_batched_full(
    model: CausalTransformerLM,
    targets: ScoringTargets,
    device: torch.device,
) -> float:
    """Score all windows in one forward pass (high memory for long books)."""
    model.eval()
    inp = targets.input_ids.to(device)
    with torch.no_grad():
        logits = model(inp)
        loss = cross_entropy_nats(
            logits[:, :-1, :],
            inp[:, 1:],
        )
    return float(loss.item())


def score_transformer_batched(
    model: CausalTransformerLM,
    targets: ScoringTargets,
    device: torch.device,
    *,
    chunk_rows: int = _DEFAULT_SCORE_CHUNK_ROWS,
) -> float:
    """Chunked scoring; same mean nats/token as :func:`score_transformer_batched_full`."""
    n_rows = targets.input_ids.size(0)
    if n_rows <= chunk_rows:
        return score_transformer_batched_full(model, targets, device)
    model.eval()
    inp_cpu = targets.input_ids
    seq_len = inp_cpu.size(1)
    tokens_per_row = max(seq_len - 1, 0)
    total_nats = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            inp = inp_cpu[start:end].to(device)
            logits = model(inp)
            chunk_mean = cross_entropy_nats(
                logits[:, :-1, :],
                inp[:, 1:],
            )
            n_tok = inp.size(0) * tokens_per_row
            total_nats += float(chunk_mean.item()) * n_tok
            total_tokens += n_tok
    return total_nats / max(total_tokens, 1)


def score_ngram_on_targets(model: SmoothedNGram, targets: ScoringTargets) -> float:
    order_m1 = model.order - 1
    logprob = model.logprob
    total = 0.0
    count = 0
    for row in range(targets.input_ids.size(0)):
        ids = targets.input_ids[row].tolist()
        for i in range(1, len(ids)):
            history = tuple(ids[max(0, i - order_m1) : i])
            total -= logprob(ids[i], history)
            count += 1
    return total / max(count, 1)


def mean_unweighted(scores: list[BookScore], key: str) -> float:
    vals = [getattr(s, key) for s in scores if getattr(s, key) is not None]
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def evaluate_pass_bar(scores: list[BookScore]) -> dict[str, object]:
    t_mean = mean_unweighted(scores, "transformer_nats_per_token")
    n_mean = mean_unweighted(scores, "ngram_nats_per_token")
    wins = sum(
        1
        for s in scores
        if s.transformer_nats_per_token is not None
        and s.ngram_nats_per_token is not None
        and s.transformer_nats_per_token < s.ngram_nats_per_token
    )
    rel = (n_mean - t_mean) / n_mean if n_mean == n_mean and n_mean > 0 else 0.0
    passed = rel >= 0.05 and wins >= 4
    return {
        "transformer_mean_nats": t_mean,
        "ngram_mean_nats": n_mean,
        "relative_improvement": rel,
        "transformer_book_wins": wins,
        "pass": passed,
    }


def score_book_with_optional_models(
    *,
    entry_id: int,
    main_targets: ScoringTargets,
    main_token_bytes: torch.Tensor,
    ngram: SmoothedNGram | None,
    transformer_model: CausalTransformerLM | None,
    nanochat_model: object | None,
    nanochat_targets: ScoringTargets | None,
    nanochat_token_bytes: torch.Tensor | None,
    device: torch.device,
) -> BookScore:
    t_nats = None
    n_nats = None
    nc_nats = None
    t_bpb = None
    n_bpb = None
    nc_bpb = None

    if transformer_model is not None:
        t_nats = score_transformer_batched(transformer_model, main_targets, device)
        t_ce = score_shifted_ce_chunked(
            transformer_model, main_targets, main_token_bytes, device
        )
        t_bpb = bits_per_byte_from_nats(t_ce.total_nats, t_ce.total_bytes)

    if ngram is not None:
        n_nats = score_ngram_on_targets(ngram, main_targets)
        n_bpb = bpb_ngram_on_targets(ngram, main_targets, main_token_bytes)

    if nanochat_model is not None and nanochat_targets is not None and nanochat_token_bytes is not None:
        nanochat_model.eval()
        nc_bpb = bpb_gpt_model(nanochat_model, nanochat_targets, nanochat_token_bytes, device)
        nc_ce = score_shifted_ce_chunked(
            nanochat_model, nanochat_targets, nanochat_token_bytes, device
        )
        nc_nats = nc_ce.mean_nats

    return BookScore(
        gutenberg_id=entry_id,
        transformer_nats_per_token=t_nats,
        ngram_nats_per_token=n_nats,
        nanochat_nats_per_token=nc_nats,
        transformer_bpb=t_bpb,
        ngram_bpb=n_bpb,
        nanochat_bpb=nc_bpb,
    )