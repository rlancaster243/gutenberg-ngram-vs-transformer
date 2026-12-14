"""Device resolution: GUTENBERG_DEVICE / --device. Safe on CPU-only CI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from gutenberg_experiment.pipeline.device import (
    DEFAULT_DEVICE_SPEC,
    parse_device_spec,
    resolve_device_kind,
    resolve_device_spec,
    select_torch_device,
)
from gutenberg_experiment.pipeline.receipt import hardware_description

ROOT = Path(__file__).resolve().parents[1]


def test_parse_device_default_is_cpu_not_auto() -> None:
    assert parse_device_spec(None) == "cpu"
    assert parse_device_spec("") == "cpu"
    assert parse_device_spec("  ") == "cpu"
    assert DEFAULT_DEVICE_SPEC == "cpu"


def test_parse_device_accepts_auto_cpu_cuda() -> None:
    assert parse_device_spec("auto") == "auto"
    assert parse_device_spec("CPU") == "cpu"
    assert parse_device_spec(" CUDA ") == "cuda"


def test_parse_device_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown device"):
        parse_device_spec("tpu")


def test_cli_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUTENBERG_DEVICE", "cuda")
    assert resolve_device_spec(cli_device="cpu") == "cpu"
    assert resolve_device_spec(env={"GUTENBERG_DEVICE": "auto"}) == "auto"


def test_env_used_when_cli_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUTENBERG_DEVICE", "auto")
    assert resolve_device_spec() == "auto"


def test_auto_selects_cuda_when_available() -> None:
    with patch.object(torch.cuda, "is_available", return_value=True):
        spec = resolve_device_spec(cli_device="auto")
        kind = resolve_device_kind(spec, cuda_available=torch.cuda.is_available())
        assert kind == "cuda"
        device = select_torch_device(cli_device="auto", cuda_available=torch.cuda.is_available())
        assert device.type == "cuda"


def test_auto_falls_back_to_cpu_when_cuda_unavailable() -> None:
    with patch.object(torch.cuda, "is_available", return_value=False):
        spec = resolve_device_spec(cli_device="auto")
        kind = resolve_device_kind(spec, cuda_available=torch.cuda.is_available())
        assert kind == "cpu"
        device = select_torch_device(cli_device="auto", cuda_available=torch.cuda.is_available())
        assert device.type == "cpu"


def test_cpu_stays_cpu_even_if_cuda_available() -> None:
    with patch.object(torch.cuda, "is_available", return_value=True):
        device = select_torch_device(cli_device="cpu", cuda_available=torch.cuda.is_available())
        assert device.type == "cpu"
        assert resolve_device_kind("cpu", cuda_available=True) == "cpu"


def test_cuda_requested_but_unavailable_raises_clear_error() -> None:
    with patch.object(torch.cuda, "is_available", return_value=False):
        with pytest.raises(RuntimeError, match="torch.cuda.is_available\\(\\) is False"):
            select_torch_device(cli_device="cuda", cuda_available=torch.cuda.is_available())
        with pytest.raises(RuntimeError, match="GUTENBERG_DEVICE=cuda"):
            resolve_device_kind("cuda", cuda_available=torch.cuda.is_available())


def test_select_torch_device_mocks_is_available_on_imported_torch() -> None:
    """Patch the torch used inside device.py (CPU-only CI)."""
    with patch("gutenberg_experiment.pipeline.device.torch.cuda.is_available", return_value=False):
        assert select_torch_device(cli_device="auto").type == "cpu"
        with pytest.raises(RuntimeError, match="is False"):
            select_torch_device(cli_device="cuda")


def test_hardware_description_records_resolved_cpu_not_cuda_presence() -> None:
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_name", return_value="NVIDIA L4"),
    ):
        desc = hardware_description(torch.device("cpu"))
        assert desc.startswith("cpu:")
        assert "NVIDIA" not in desc


def test_hardware_description_records_resolved_cuda() -> None:
    with patch.object(torch.cuda, "get_device_name", return_value="NVIDIA L4"):
        assert hardware_description(torch.device("cuda")) == "cuda:NVIDIA L4"
        assert hardware_description("cuda") == "cuda:NVIDIA L4"


def test_hardware_description_default_is_cpu_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GUTENBERG_DEVICE", raising=False)
    with (
        patch("gutenberg_experiment.pipeline.device.torch.cuda.is_available", return_value=True),
        patch.object(torch.cuda, "get_device_name", return_value="NVIDIA L4"),
    ):
        desc = hardware_description()
        assert desc.startswith("cpu:")


def test_run_cli_help_includes_device() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "gutenberg_experiment.cli", "run", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--device" in proc.stdout
    assert "auto" in proc.stdout
    assert "cuda" in proc.stdout


def test_run_py_uses_select_torch_device_not_hardcoded_cpu() -> None:
    text = (ROOT / "gutenberg_experiment" / "pipeline" / "run.py").read_text(encoding="utf-8")
    assert 'device = torch.device("cpu")' not in text
    assert "select_torch_device" in text
    assert "maybe_run_cuda_preflight" in text
    assert "collect_runtime_info" in text
    assert "receipt_path=out" in text
    assert "image=runtime_info.get(\"image\")" in text or "image=runtime_info[" in text
