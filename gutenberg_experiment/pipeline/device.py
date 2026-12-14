"""Compute device selection for the experiment.

``parse_device_spec`` / ``resolve_device_kind`` are pure. ``select_torch_device``
uses ``torch.cuda.is_available`` (mocked in CPU-only CI).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

import torch

VALID_DEVICES = frozenset({"auto", "cpu", "cuda"})
DEFAULT_DEVICE_SPEC = "cpu"


def parse_device_spec(spec: str | None) -> str:
    """Normalize a device spec. Empty/None defaults to CPU (not auto)."""
    if spec is None:
        return DEFAULT_DEVICE_SPEC
    value = spec.strip().lower()
    if not value:
        return DEFAULT_DEVICE_SPEC
    if value not in VALID_DEVICES:
        raise ValueError(
            f"Unknown device {spec!r}; valid: {sorted(VALID_DEVICES)} "
            "(auto = cuda if available else cpu)"
        )
    return value


def resolve_device_spec(
    *,
    cli_device: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """CLI ``--device`` wins over ``GUTENBERG_DEVICE``; default is CPU."""
    if cli_device is not None:
        return parse_device_spec(cli_device)
    environ = os.environ if env is None else env
    return parse_device_spec(environ.get("GUTENBERG_DEVICE"))


def resolve_device_kind(spec: str, *, cuda_available: bool) -> str:
    """Map a spec to ``cpu`` or ``cuda``.

    * ``cpu`` — always CPU, even if CUDA is present (default behavior).
    * ``cuda`` — require CUDA; raise if ``cuda_available`` is false.
    * ``auto`` — CUDA when available, otherwise CPU.
    """
    parsed = parse_device_spec(spec)
    if parsed == "cpu":
        return "cpu"
    if parsed == "cuda":
        if not cuda_available:
            raise RuntimeError(
                "CUDA device requested (--device cuda or GUTENBERG_DEVICE=cuda) "
                "but torch.cuda.is_available() is False"
            )
        return "cuda"
    if parsed == "auto":
        return "cuda" if cuda_available else "cpu"
    raise ValueError(f"Unknown device {spec!r}; valid: {sorted(VALID_DEVICES)}")


def select_torch_device(
    *,
    cli_device: str | None = None,
    env: Mapping[str, str] | None = None,
    cuda_available: bool | None = None,
) -> torch.device:
    """Resolve ``GUTENBERG_DEVICE`` / ``--device`` to a ``torch.device``."""
    spec = resolve_device_spec(cli_device=cli_device, env=env)
    available = torch.cuda.is_available() if cuda_available is None else cuda_available
    kind = resolve_device_kind(spec, cuda_available=available)
    return torch.device(kind)


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    spec = argv[0] if argv else None
    try:
        parsed = parse_device_spec(spec)
        kind = resolve_device_kind(parsed, cuda_available=torch.cuda.is_available())
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(kind)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
