"""Build and validate the nanochat GPT (~5.2M non-embedding parameters, ~11.5M total)."""

from __future__ import annotations

import gc
from dataclasses import dataclass

from gutenberg_experiment.constants import MAX_SEQ_LEN, VOCAB_SIZE
from gutenberg_experiment.nanochat import ensure_nanochat_importable


@dataclass(frozen=True)
class NanochatBuildInfo:
    depth: int
    model_dim: int
    vocab_size: int
    sequence_len: int
    param_total: int
    param_non_embedding: int
    window_pattern: str

    def to_receipt_dict(self, *, pin: str) -> dict[str, object]:
        return {
            "pin": pin,
            "depth": self.depth,
            "model_dim": self.model_dim,
            "vocab_size": self.vocab_size,
            "param_total": self.param_total,
            "param_non_embedding": self.param_non_embedding,
            "window_pattern": self.window_pattern,
        }


def non_embedding_param_count(model) -> int:  # noqa: ANN001
    counts = model.num_scaling_params()
    return counts["transformer_matrices"] + counts["lm_head"] + counts["scalars"]


def build_gpt_for_budget(
    *,
    vocab_size: int = VOCAB_SIZE,
    sequence_len: int = MAX_SEQ_LEN,
    target_non_embedding: int = 5_000_000,
    min_non_embedding: int = 3_000_000,
    max_non_embedding: int = 8_000_000,
    aspect_ratio: int = 64,
    head_dim: int = 128,
    window_pattern: str = "L",
):
    ensure_nanochat_importable()
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.hyperparams import model_dims_from_depth

    best = None
    best_dist = float("inf")
    for depth in range(4, 24):
        dims = model_dims_from_depth(depth, aspect_ratio=aspect_ratio, head_dim=head_dim)
        config = GPTConfig(
            sequence_len=sequence_len,
            vocab_size=vocab_size,
            n_layer=depth,
            n_head=dims.num_heads,
            n_kv_head=dims.num_heads,
            n_embd=dims.model_dim,
            window_pattern=window_pattern,
        )
        model = GPT(config)
        ne = non_embedding_param_count(model)
        if ne > max_non_embedding:
            del model
            break
        dist = abs(ne - target_non_embedding)
        if min_non_embedding <= ne <= max_non_embedding and dist < best_dist:
            prev = best
            best_dist = dist
            model.init_weights()
            best = (model, depth, dims.model_dim, ne, model.num_scaling_params()["total"])
            del prev
        else:
            del model
    gc.collect()
    if best is None:
        raise RuntimeError(
            f"No nanochat depth gives non-embedding params in "
            f"[{min_non_embedding}, {max_non_embedding}]"
        )
    model, depth, model_dim, ne, total = best
    info = NanochatBuildInfo(
        depth=depth,
        model_dim=model_dim,
        vocab_size=vocab_size,
        sequence_len=sequence_len,
        param_total=total,
        param_non_embedding=ne,
        window_pattern=window_pattern,
    )
    return model, info


def assert_param_budget(info: NanochatBuildInfo) -> None:
    if not (3_000_000 <= info.param_non_embedding <= 8_000_000):
        raise ValueError(
            f"nanochat non-embedding params {info.param_non_embedding} outside [3M, 8M]"
        )