"""Run-receipt runtime fields (device, dtype, compile, torch, python)."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

from gutenberg_experiment.nanochat import ensure_nanochat_importable
from gutenberg_experiment.pipeline.receipt import (
    RunReceipt,
    collect_runtime_info,
    resolve_image_name,
    write_abort_receipt,
)

ensure_nanochat_importable()


def test_collect_runtime_info_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NANOCHAT_NO_COMPILE", raising=False)
    with (
        patch("gutenberg_experiment.pipeline.device.torch.cuda.is_available", return_value=False),
        patch("torch.cuda.is_available", return_value=False),
        patch("nanochat.common.COMPUTE_DTYPE", torch.float32),
    ):
        info = collect_runtime_info(torch.device("cpu"))
    assert info["device"] == "cpu"
    assert info["nanochat_compute_dtype"] == "fp32"
    assert info["torch_compile"] is False
    assert info["torch_version"] == torch.__version__
    assert "torch_cuda_version" in info
    assert info["python_version"]
    assert "image" in info


def test_collect_runtime_info_cuda_bf16_and_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NANOCHAT_NO_COMPILE", "0")
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("gutenberg_experiment.pipeline.device.torch.cuda.is_available", return_value=True),
        patch("nanochat.common.COMPUTE_DTYPE", torch.bfloat16),
        patch("torch.version.cuda", "12.4", create=True),
    ):
        info = collect_runtime_info(torch.device("cuda"))
    assert info["device"] == "cuda"
    assert info["nanochat_compute_dtype"] == "bf16"
    assert info["torch_compile"] is True
    assert info["torch_version"] == torch.__version__
    assert info["torch_cuda_version"] == "12.4"


def test_torch_compile_follows_nanochat_no_compile_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NANOCHAT_NO_COMPILE", "1")
    with patch("torch.cuda.is_available", return_value=True):
        info = collect_runtime_info(torch.device("cuda"))
    assert info["torch_compile"] is False


def test_run_receipt_writes_runtime_fields() -> None:
    info = collect_runtime_info(torch.device("cpu"))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "run_receipt.json"
        receipt = RunReceipt(
            git_commit="a" * 40,
            corpus_manifest_sha256="b" * 64,
            tokenizer_sha256="c" * 64,
            seed=42,
            hardware="cpu:test",
            runtime_seconds=1.0,
            tokens_processed=0,
            per_book=[],
            pass_bar={},
            mode="full",
            **info,
        )
        receipt.write(path)
        data = json.loads(path.read_text(encoding="utf-8"))
    assert data["device"] == "cpu"
    assert data["nanochat_compute_dtype"] in {"bf16", "fp16", "fp32"}
    assert isinstance(data["torch_compile"], bool)
    assert data["torch_version"] == torch.__version__
    assert "torch_cuda_version" in data
    assert data["python_version"]
    assert "image" in data
    assert "abort_reason" in data


def test_resolve_image_name_prefers_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "GUTENBERG_IMAGE",
        "projects/debian-cloud/global/images/debian-12-bookworm-v20251210",
    )
    assert resolve_image_name() == "projects/debian-cloud/global/images/debian-12-bookworm-v20251210"


def test_resolve_image_name_from_metadata_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUTENBERG_IMAGE", raising=False)
    monkeypatch.delenv("GCE_METADATA_HOST", raising=False)

    class _Resp:
        def read(self) -> bytes:
            return b"projects/deeplearning-platform-release/global/images/common-cu129-v1"

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    with patch("urllib.request.urlopen", return_value=_Resp()):
        value = resolve_image_name(fetch_metadata=True)
    assert value == "projects/deeplearning-platform-release/global/images/common-cu129-v1"


def test_collect_runtime_info_includes_image_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "GUTENBERG_IMAGE",
        "projects/deeplearning-platform-release/global/images/common-cu129-ubuntu-2404-nvidia-580-v20251207",
    )
    with (
        patch("gutenberg_experiment.pipeline.device.torch.cuda.is_available", return_value=False),
        patch("torch.cuda.is_available", return_value=False),
        patch("nanochat.common.COMPUTE_DTYPE", torch.float32),
    ):
        info = collect_runtime_info(torch.device("cpu"))
    assert "common-cu129" in str(info["image"])


def test_write_abort_receipt_includes_runtime_and_reason(tmp_path: Path) -> None:
    path = tmp_path / "run_receipt.json"
    runtime = {
        "device": "cuda",
        "nanochat_compute_dtype": "bf16",
        "torch_compile": True,
        "torch_version": "2.5.0+cu124",
        "torch_cuda_version": "12.4",
        "python_version": "3.12.3",
        "image": "projects/deeplearning-platform-release/global/images/common-cu129-v1",
    }
    receipt = write_abort_receipt(
        path,
        reason="CUDA preflight exceeded 4 GiB for arm=transformer",
        seed=7,
        mode="full",
        arms=["nanochat"],
        hardware="cuda:NVIDIA L4",
        git_commit="a" * 40,
        runtime_info=runtime,
        runtime_seconds=12.5,
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert receipt.status == "aborted"
    assert data["status"] == "aborted"
    assert data["stage"] == "preflight"
    assert "4 GiB" in data["abort_reason"]
    assert data["device"] == "cuda"
    assert data["nanochat_compute_dtype"] == "bf16"
    assert data["torch_compile"] is True
    assert data["torch_version"] == "2.5.0+cu124"
    assert data["torch_cuda_version"] == "12.4"
    assert data["python_version"] == "3.12.3"
    assert data["image"] == runtime["image"]
    assert data["seed"] == 7
    assert data["hardware"] == "cuda:NVIDIA L4"
