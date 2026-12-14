"""Run receipt JSON for reproducibility."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import urllib.request
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunReceipt:
    git_commit: str
    corpus_manifest_sha256: str
    tokenizer_sha256: str
    seed: int
    hardware: str
    runtime_seconds: float
    tokens_processed: int
    per_book: list[dict[str, Any]]
    pass_bar: dict[str, Any]
    mode: str
    status: str = "complete"
    stage: str = "done"
    last_completed_stage: str | None = None
    ngram_order: int | None = None
    stage_peak_rss_mib: dict[str, float] | None = None
    arms: list[str] = field(default_factory=list)
    bits_per_byte: dict[str, Any] = field(default_factory=dict)
    nanochat: dict[str, Any] | None = None
    nanochat_tokenizer_sha256: str | None = None
    device: str | None = None
    nanochat_compute_dtype: str | None = None
    torch_compile: bool | None = None
    torch_version: str | None = None
    torch_cuda_version: str | None = None
    python_version: str | None = None
    image: str | None = None
    abort_reason: str | None = None

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)


_GIT_SHA40 = re.compile(r"^[0-9a-f]{40}$")


def git_head() -> str:
    env_commit = os.environ.get("GUTENBERG_GIT_COMMIT", "")
    if _GIT_SHA40.match(env_commit):
        return env_commit
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:
        return "unknown"


def hardware_description(device: str | object | None = None) -> str:
    """Describe the resolved compute device for the run receipt.

    Defaults to CPU even when CUDA is present, matching ``GUTENBERG_DEVICE``
    / ``--device`` (default ``cpu``). Pass the resolved device so receipts
    record what the run actually used.

    Torch is imported lazily so receipt/progress stay importable before torch
    is installed (GCP startup, SIGTERM helper).
    """
    cpu_label = f"cpu:{platform.processor() or platform.machine()}"
    try:
        import torch

        from gutenberg_experiment.pipeline.device import select_torch_device

        if device is None:
            resolved = select_torch_device()
        elif isinstance(device, torch.device):
            resolved = device
        else:
            kind = str(device).split(":", 1)[0].strip().lower() or "cpu"
            resolved = torch.device(kind)
        if resolved.type == "cuda":
            try:
                return f"cuda:{torch.cuda.get_device_name(0)}"
            except Exception:
                return "cuda"
        return cpu_label
    except Exception:
        return cpu_label


def _dtype_label(dtype: object) -> str:
    import torch

    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.float32:
        return "fp32"
    return str(dtype).replace("torch.", "")


def torch_compile_enabled(*, cuda_available: bool | None = None) -> bool:
    """Whether nanochat's fused optimizer steps would run under torch.compile.

    Matches ``nanochat.optim._compile_if_requested``: compile unless
    ``NANOCHAT_NO_COMPILE=1``, defaulting to off on CPU and on when CUDA is
    available.
    """
    import torch

    available = torch.cuda.is_available() if cuda_available is None else cuda_available
    default = "1" if not available else "0"
    return os.environ.get("NANOCHAT_NO_COMPILE", default) != "1"


def collect_runtime_info(device: str | object | None = None) -> dict[str, Any]:
    """Fields recorded on the run receipt for the resolved compute stack."""
    import torch

    from gutenberg_experiment.nanochat import ensure_nanochat_importable
    from gutenberg_experiment.pipeline.device import select_torch_device

    if device is None:
        resolved = select_torch_device()
    elif isinstance(device, torch.device):
        resolved = device
    else:
        kind = str(device).split(":", 1)[0].strip().lower() or "cpu"
        resolved = torch.device(kind)

    ensure_nanochat_importable()
    from nanochat import common as nanochat_common

    return {
        "device": resolved.type,
        "nanochat_compute_dtype": _dtype_label(nanochat_common.COMPUTE_DTYPE),
        "torch_compile": torch_compile_enabled(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "python_version": platform.python_version() or sys.version.split()[0],
        "image": resolve_image_name(),
    }


_METADATA_IMAGE_URL = "http://metadata.google.internal/computeMetadata/v1/instance/image"


def _looks_like_gce(environ: Mapping[str, str]) -> bool:
    flag = (environ.get("GUTENBERG_FETCH_IMAGE_METADATA") or "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    if environ.get("GCE_METADATA_HOST"):
        return True
    try:
        product = Path("/sys/class/dmi/id/product_name").read_text(encoding="utf-8").strip()
    except Exception:
        return False
    return product in {"Google Compute Engine", "Google"}


def resolve_image_name(
    *,
    env: Mapping[str, str] | None = None,
    fetch_metadata: bool | None = None,
) -> str | None:
    """Resolved GCE image: ``GUTENBERG_IMAGE`` env, else the metadata server."""
    environ = os.environ if env is None else env
    from_env = (environ.get("GUTENBERG_IMAGE") or "").strip()
    if from_env:
        return from_env
    should_fetch = _looks_like_gce(environ) if fetch_metadata is None else fetch_metadata
    if not should_fetch:
        return None
    try:
        req = urllib.request.Request(
            _METADATA_IMAGE_URL,
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            value = resp.read().decode("utf-8", errors="replace").strip()
            return value or None
    except Exception:
        return None


def collect_runtime_info_best_effort(device: str | object | None = None) -> dict[str, Any]:
    """Runtime fields for abort receipts when torch/nanochat may be missing."""
    try:
        return collect_runtime_info(device)
    except Exception:
        return {
            "device": None,
            "nanochat_compute_dtype": None,
            "torch_compile": None,
            "torch_version": None,
            "torch_cuda_version": None,
            "python_version": platform.python_version() or sys.version.split()[0],
            "image": resolve_image_name(),
        }


def write_abort_receipt(
    path: Path,
    *,
    reason: str,
    seed: int = 42,
    mode: str = "full",
    arms: list[str] | None = None,
    hardware: str | None = None,
    git_commit: str | None = None,
    runtime_info: dict[str, Any] | None = None,
    runtime_seconds: float = 0.0,
    corpus_manifest_sha256: str = "",
    tokenizer_sha256: str = "",
) -> RunReceipt:
    """Write a run receipt for a preflight abort, with runtime fields filled."""
    info = runtime_info if runtime_info is not None else collect_runtime_info_best_effort()
    hw = hardware
    if hw is None:
        try:
            hw = hardware_description()
        except Exception:
            hw = ""
    receipt = RunReceipt(
        git_commit=git_commit or git_head(),
        corpus_manifest_sha256=corpus_manifest_sha256,
        tokenizer_sha256=tokenizer_sha256,
        seed=seed,
        hardware=hw or "",
        runtime_seconds=runtime_seconds,
        tokens_processed=0,
        per_book=[],
        pass_bar={},
        mode=mode,
        status="aborted",
        stage="preflight",
        abort_reason=reason,
        arms=list(arms or []),
        device=info.get("device"),
        nanochat_compute_dtype=info.get("nanochat_compute_dtype"),
        torch_compile=info.get("torch_compile"),
        torch_version=info.get("torch_version"),
        torch_cuda_version=info.get("torch_cuda_version"),
        python_version=info.get("python_version"),
        image=info.get("image"),
    )
    receipt.write(path)
    print(f"ABORT_RECEIPT path={path} reason={reason}", flush=True)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gutenberg_experiment.pipeline.receipt")
    sub = parser.add_subparsers(dest="cmd", required=True)
    abort = sub.add_parser("abort", help="Write a preflight-abort run receipt")
    abort.add_argument("--reason", required=True)
    abort.add_argument("--path", required=True, type=Path)
    abort.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "42")))
    abort.add_argument("--mode", default="full")
    args = parser.parse_args(argv)
    if args.cmd == "abort":
        write_abort_receipt(args.path, reason=args.reason, seed=args.seed, mode=args.mode)
        return 0
    return 1


def results_metadata_block(receipt: RunReceipt) -> str:
    """Compact fields echoed in GCP RESULTS alongside the tar."""
    parts = [
        f"arms={','.join(receipt.arms) if receipt.arms else 'all'}",
        f"nanochat_pin={receipt.nanochat.get('pin') if receipt.nanochat else 'n/a'}",
        f"nanochat_depth={receipt.nanochat.get('depth') if receipt.nanochat else 'n/a'}",
        f"nanochat_tokens={receipt.nanochat.get('tokens_processed') if receipt.nanochat else 'n/a'}",
    ]
    return " ".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())