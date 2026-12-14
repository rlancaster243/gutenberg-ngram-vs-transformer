"""Minimal nanochat common utilities (CPU-safe subset of upstream common.py)."""

from __future__ import annotations

import os

import torch

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _detect_compute_dtype() -> tuple[torch.dtype, str]:
    env = os.environ.get("NANOCHAT_DTYPE")
    if env is not None:
        return _DTYPE_MAP[env], f"set via NANOCHAT_DTYPE={env}"
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        if capability >= (8, 0):
            return torch.bfloat16, f"CUDA SM {capability[0]}{capability[1]}"
        return torch.float32, f"CUDA pre-Ampere SM {capability[0]}{capability[1]}"
    return torch.float32, "cpu"


COMPUTE_DTYPE, COMPUTE_DTYPE_REASON = _detect_compute_dtype()


def print0(s: str = "", **kwargs: object) -> None:
    print(s, **kwargs)


def get_dist_info() -> tuple[bool, int, int, int]:
    return False, 0, 0, 1