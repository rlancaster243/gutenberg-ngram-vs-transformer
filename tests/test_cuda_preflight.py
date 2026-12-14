"""CUDA preflight helpers (no GPU required)."""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from gutenberg_experiment.pipeline.cuda_preflight import (
    CUDA_PREFLIGHT_LIMIT_BYTES,
    PREFLIGHT_GUTENBERG_ID,
    assert_cuda_memory_within_limit,
    maybe_run_cuda_preflight,
    run_cuda_preflight,
    text_for_gutenberg_id,
)


class _DummyModel:
    def to(self, _device: object) -> _DummyModel:
        return self

    def eval(self) -> _DummyModel:
        return self


def _preflight_pairs() -> list[tuple[object, str]]:
    return [
        (SimpleNamespace(gutenberg_id=35), "short"),
        (SimpleNamespace(gutenberg_id=514), "little women " * 20),
    ]


def _patch_preflight_stack(*, peaks: list[int]):
    dummy = _DummyModel()
    gpt = _DummyModel()
    return (
        patch(
            "gutenberg_experiment.pipeline.cuda_preflight.tokenize_book",
            return_value=[1, 2, 3, 4],
        ),
        patch(
            "gutenberg_experiment.pipeline.cuda_preflight.build_scoring_windows",
            return_value=SimpleNamespace(input_ids=torch.zeros(2, 8, dtype=torch.long)),
        ),
        patch(
            "gutenberg_experiment.pipeline.cuda_preflight.token_bytes_table_huggingface",
            return_value=torch.ones(8, dtype=torch.int64),
        ),
        patch(
            "gutenberg_experiment.pipeline.cuda_preflight.default_config_for_budget",
            return_value=SimpleNamespace(),
        ),
        patch(
            "gutenberg_experiment.pipeline.cuda_preflight.CausalTransformerLM",
            return_value=dummy,
        ),
        patch(
            "gutenberg_experiment.nanochat.model.build_gpt_for_budget",
            return_value=(gpt, SimpleNamespace()),
        ),
        patch(
            "gutenberg_experiment.pipeline.cuda_preflight.score_shifted_ce_chunked",
            return_value=SimpleNamespace(mean_nats=1.0, total_nats=1.0, total_bytes=1),
        ),
        patch("torch.cuda.empty_cache"),
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.max_memory_allocated", side_effect=list(peaks)),
    )


@contextmanager
def _mocked_cuda_preflight(*, peaks: list[int]):
    with ExitStack() as stack:
        for ctx in _patch_preflight_stack(peaks=peaks):
            stack.enter_context(ctx)
        yield


def test_preflight_targets_longest_test_book_514() -> None:
    assert PREFLIGHT_GUTENBERG_ID == 514
    assert CUDA_PREFLIGHT_LIMIT_BYTES == 4 * 1024 ** 3


def test_memory_limit_allows_exactly_4_gib() -> None:
    assert_cuda_memory_within_limit(CUDA_PREFLIGHT_LIMIT_BYTES)
    assert_cuda_memory_within_limit(CUDA_PREFLIGHT_LIMIT_BYTES - 1)


def test_memory_limit_rejects_above_4_gib() -> None:
    with pytest.raises(MemoryError, match="max_memory_allocated"):
        assert_cuda_memory_within_limit(CUDA_PREFLIGHT_LIMIT_BYTES + 1)


def test_text_for_gutenberg_id_finds_book() -> None:
    pairs = [
        (SimpleNamespace(gutenberg_id=35), "short"),
        (SimpleNamespace(gutenberg_id=514), "little women"),
    ]
    assert text_for_gutenberg_id(pairs) == "little women"


def test_text_for_gutenberg_id_missing_514() -> None:
    with pytest.raises(RuntimeError, match="gutenberg_id=514"):
        text_for_gutenberg_id([(SimpleNamespace(gutenberg_id=35), "x")])


def test_maybe_run_cuda_preflight_skips_cpu() -> None:
    assert (
        maybe_run_cuda_preflight(
            tokenizer=None,
            test_pairs=[],
            device=torch.device("cpu"),
        )
        is None
    )


def test_run_cuda_preflight_requires_cuda() -> None:
    with pytest.raises(RuntimeError, match="CUDA device"):
        run_cuda_preflight(
            tokenizer=None,
            test_pairs=_preflight_pairs(),
            device=torch.device("cpu"),
        )


def test_run_cuda_preflight_scores_transformer_and_nanochat(capsys: pytest.CaptureFixture[str]) -> None:
    with _mocked_cuda_preflight(peaks=[1000, 2000]):
        used = run_cuda_preflight(
            tokenizer=MagicMock(),
            test_pairs=_preflight_pairs(),
            device=torch.device("cuda"),
        )
    assert used == {"transformer": 1000, "nanochat": 2000}
    log = capsys.readouterr().out
    assert "arm=transformer" in log
    assert "arm=nanochat" in log
    assert "gutenberg_id=514" in log
    assert "max_memory_allocated=1000" in log
    assert "max_memory_allocated=2000" in log


def test_run_cuda_preflight_fails_if_transformer_exceeds_4_gib() -> None:
    over = CUDA_PREFLIGHT_LIMIT_BYTES + 1
    with _mocked_cuda_preflight(peaks=[over, 1]):
        with pytest.raises(MemoryError, match="transformer"):
            run_cuda_preflight(
                tokenizer=MagicMock(),
                test_pairs=_preflight_pairs(),
                device=torch.device("cuda"),
            )


def test_run_cuda_preflight_fails_if_nanochat_exceeds_4_gib() -> None:
    over = CUDA_PREFLIGHT_LIMIT_BYTES + 1
    with _mocked_cuda_preflight(peaks=[1, over]):
        with pytest.raises(MemoryError, match="nanochat"):
            run_cuda_preflight(
                tokenizer=MagicMock(),
                test_pairs=_preflight_pairs(),
                device=torch.device("cuda"),
            )


def test_run_cuda_preflight_allows_exactly_4_gib_on_both_arms() -> None:
    with _mocked_cuda_preflight(
        peaks=[CUDA_PREFLIGHT_LIMIT_BYTES, CUDA_PREFLIGHT_LIMIT_BYTES]
    ):
        used = run_cuda_preflight(
            tokenizer=MagicMock(),
            test_pairs=_preflight_pairs(),
            device=torch.device("cuda"),
        )
    assert used["transformer"] == CUDA_PREFLIGHT_LIMIT_BYTES
    assert used["nanochat"] == CUDA_PREFLIGHT_LIMIT_BYTES


def test_preflight_abort_writes_receipt_with_runtime_fields(tmp_path: Path) -> None:
    receipt = tmp_path / "run_receipt.json"
    over = CUDA_PREFLIGHT_LIMIT_BYTES + 1
    runtime = {
        "device": "cuda",
        "nanochat_compute_dtype": "bf16",
        "torch_compile": True,
        "torch_version": "2.5.0",
        "torch_cuda_version": "12.4",
        "python_version": "3.12.3",
        "image": (
            "projects/deeplearning-platform-release/global/images/"
            "common-cu129-ubuntu-2404-nvidia-580-v20251207"
        ),
    }
    with _mocked_cuda_preflight(peaks=[over, 1]):
        with pytest.raises(MemoryError, match="transformer"):
            maybe_run_cuda_preflight(
                tokenizer=MagicMock(),
                test_pairs=_preflight_pairs(),
                device=torch.device("cuda"),
                receipt_path=receipt,
                abort_receipt_kwargs={
                    "runtime_info": runtime,
                    "seed": 42,
                    "hardware": "cuda:NVIDIA L4",
                    "git_commit": "b" * 40,
                },
            )
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert data["status"] == "aborted"
    assert data["stage"] == "preflight"
    assert "transformer" in data["abort_reason"]
    assert data["device"] == "cuda"
    assert data["nanochat_compute_dtype"] == "bf16"
    assert data["torch_compile"] is True
    assert data["torch_version"] == "2.5.0"
    assert data["torch_cuda_version"] == "12.4"
    assert data["python_version"] == "3.12.3"
    assert "common-cu129" in data["image"]
