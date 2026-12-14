"""Depth-to-width and muP-style scaling helpers from nanochat base_train (pinned commit)."""

from __future__ import annotations

import math
from dataclasses import dataclass

# Reference constants from scripts/base_train.py at 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
DEFAULT_ASPECT_RATIO = 64
DEFAULT_HEAD_DIM = 128
D12_DEPTH = 12
B_REF = 2**19
TARGET_PARAM_DATA_RATIO = 12


@dataclass(frozen=True)
class ModelDims:
    depth: int
    model_dim: int
    num_heads: int


def model_dims_from_depth(
    depth: int,
    *,
    aspect_ratio: int = DEFAULT_ASPECT_RATIO,
    head_dim: int = DEFAULT_HEAD_DIM,
) -> ModelDims:
    """Model dim is nudged to nearest multiple of head_dim (see build_model_meta)."""
    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
    return ModelDims(depth=depth, model_dim=model_dim, num_heads=num_heads)


def batch_lr_scale(total_batch_size: int, *, b_ref: int = B_REF) -> float:
    batch_ratio = total_batch_size / b_ref
    if batch_ratio == 1.0:
        return 1.0
    return batch_ratio**0.5


def scaled_weight_decay(
    weight_decay: float,
    *,
    total_batch_size: int,
    target_tokens: int,
    d_ref_tokens: float,
    b_ref: int = B_REF,
) -> float:
    """T_epoch scaling from nanochat base_train (AdamW theory, applied to Muon WD)."""
    return weight_decay * math.sqrt(total_batch_size / b_ref) * (d_ref_tokens / target_tokens)