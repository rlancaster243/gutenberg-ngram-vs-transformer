"""Nanochat stage reports live step/tokens and ordered sub-stage markers."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import pytest
import torch

from gutenberg_experiment.constants import FIXTURES_DIR, TRANSFORMER_MAX_WALL_SECONDS
from gutenberg_experiment.nanochat import ensure_nanochat_importable
from gutenberg_experiment.nanochat.model import NanochatBuildInfo, non_embedding_param_count
from gutenberg_experiment.pipeline.progress import ProgressTracker
from gutenberg_experiment.pipeline.run import run_experiment
from gutenberg_experiment.training import train_nanochat as train_mod
from gutenberg_experiment.training.train_nanochat import train_nanochat_gpt

ROOT = Path(__file__).resolve().parents[1]
CANARY_FIXTURES = FIXTURES_DIR / "canary"

NANOCHAT_SUBSTAGE_ORDER = (
    "nanochat_bpe",
    "nanochat_model",
    "nanochat_encode",
    "nanochat_train",
    "nanochat_val",
    "nanochat_val_score",
    "nanochat_test_score",
)


class _FakeNanochatTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):  # noqa: ARG002
        n = max(len(text), 80)

        class _Enc:
            ids = [(i % 50) + 1 for i in range(n)]

        return _Enc()

    def token_to_id(self, piece: str) -> int | None:
        if piece == "<|bos|>":
            return 0
        return None


def _tiny_gpt(*, vocab_size: int = 64, sequence_len: int = 16, depth: int = 1):
    ensure_nanochat_importable()
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.hyperparams import model_dims_from_depth

    dims = model_dims_from_depth(depth, aspect_ratio=32, head_dim=32)
    config = GPTConfig(
        sequence_len=sequence_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=dims.num_heads,
        n_kv_head=dims.num_heads,
        n_embd=dims.model_dim,
        window_pattern="L",
    )
    model = GPT(config)
    model.init_weights()
    info = NanochatBuildInfo(
        depth=depth,
        model_dim=dims.model_dim,
        vocab_size=vocab_size,
        sequence_len=sequence_len,
        param_total=model.num_scaling_params()["total"],
        param_non_embedding=non_embedding_param_count(model),
        window_pattern="L",
    )
    return model, info


def test_train_nanochat_gpt_on_step_reports_step_and_tokens():
    device = torch.device("cpu")
    model, info = _tiny_gpt()
    seen: list[tuple[int, int, float]] = []

    def on_step(step: int, tokens_seen: int, loss: float) -> None:
        seen.append((step, tokens_seen, loss))

    stages: list[str] = []

    def on_stage(name: str) -> None:
        stages.append(name)

    _, stats = train_nanochat_gpt(
        model,
        info,
        ["alpha beta gamma " * 40],
        ["delta epsilon " * 40],
        _FakeNanochatTokenizer(),
        seed=0,
        device=device,
        batch_size=2,
        max_wall_seconds=30.0,
        max_tokens=2 * 2 * info.sequence_len,
        on_step=on_step,
        on_stage=on_stage,
        val_every=1,
    )

    assert seen, "on_step must run once per optimizer step"
    steps, tokens, losses = zip(*seen, strict=True)
    assert list(steps) == list(range(1, len(seen) + 1))
    assert len(seen) == stats.steps
    assert tokens[-1] == stats.tokens_processed
    assert tokens[-1] == 2 * info.sequence_len * stats.steps
    assert all(loss == loss for loss in losses)
    for name in ("nanochat_encode", "nanochat_train", "nanochat_val"):
        assert name in stages


def _write_tiny_catalog(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "rights": "U.S. public domain (Project Gutenberg) — synthetic fixtures for CI",
                "expected_splits": {"train": 1, "validation": 1, "test": 1},
                "books": [
                    {
                        "gutenberg_id": 90001,
                        "title": "Canary Train A",
                        "author": "Fixture Author",
                        "split": "train",
                    },
                    {
                        "gutenberg_id": 90002,
                        "title": "Canary Train B",
                        "author": "Fixture Author Two",
                        "split": "validation",
                    },
                    {
                        "gutenberg_id": 90003,
                        "title": "Canary Validation",
                        "author": "Fixture Author Three",
                        "split": "test",
                    },
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _pad_fixture_text(src: Path) -> str:
    body = src.read_text(encoding="utf-8")
    extra = "The river ran past the mill every morning. " * 80
    end = "*** END OF"
    idx = body.find(end)
    if idx == -1:
        return body.rstrip() + "\n" + extra + "\n"
    return body[:idx] + extra + "\n" + body[idx:]


def test_tiny_nanochat_run_moves_tracker_and_emits_substages_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    art = tmp_path / "artifacts"
    art.mkdir()
    catalog_path = tmp_path / "catalog.json"
    manifest_path = tmp_path / "nested" / "manifest.json"
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()
    _write_tiny_catalog(catalog_path)
    for gid in (90001, 90002, 90003):
        (fixture_dir / f"{gid}.txt").write_text(
            _pad_fixture_text(CANARY_FIXTURES / f"{gid}.txt"), encoding="utf-8"
        )

    monkeypatch.setattr("gutenberg_experiment.data.manifest.MANIFEST_PATH", manifest_path)
    monkeypatch.setattr("gutenberg_experiment.pipeline.run.ARTIFACTS_DIR", art)
    monkeypatch.setattr("gutenberg_experiment.tokenizer.train.ARTIFACTS_DIR", art)
    monkeypatch.setattr(
        "gutenberg_experiment.tokenizer.nanochat_bpe.NANOCHAT_TOKENIZER_DIR",
        art / "nanochat_tokenizer",
    )
    monkeypatch.setattr(
        "gutenberg_experiment.tokenizer.nanochat_bpe.NANOCHAT_TOKENIZER_PATH",
        art / "nanochat_tokenizer" / "tokenizer.json",
    )

    def _tiny_budget(**_kwargs):
        # rotary cache is sequence_len * 10; scoring windows use MAX_SEQ_LEN=256.
        return _tiny_gpt(vocab_size=8192, sequence_len=32, depth=1)

    monkeypatch.setattr(
        "gutenberg_experiment.nanochat.model.build_gpt_for_budget", _tiny_budget
    )
    monkeypatch.setattr(
        "gutenberg_experiment.nanochat.model.assert_param_budget", lambda _info: None
    )

    real_train = train_mod.train_nanochat_gpt

    def _short_train(*args, **kwargs):
        assert kwargs.get("on_step") is not None, "run.py must wire on_step"
        kwargs["max_tokens"] = 64
        kwargs["max_wall_seconds"] = 60.0
        kwargs["batch_size"] = 2
        kwargs["val_every"] = 1
        return real_train(*args, **kwargs)

    monkeypatch.setattr(train_mod, "train_nanochat_gpt", _short_train)

    stages: list[str] = []
    max_step = 0
    max_tokens = 0
    bpe_counters: list[tuple[object, object]] = []
    orig_update = ProgressTracker.update

    def _capturing_update(self, *, force_flush: bool = False, **kwargs):
        nonlocal max_step, max_tokens
        if "stage" in kwargs:
            stages.append(str(kwargs["stage"]))
        if kwargs.get("stage") == "nanochat_bpe":
            bpe_counters.append((kwargs.get("step"), kwargs.get("tokens_seen")))
        if "step" in kwargs:
            max_step = max(max_step, int(kwargs["step"]))
        if "tokens_seen" in kwargs:
            max_tokens = max(max_tokens, int(kwargs["tokens_seen"]))
        return orig_update(self, force_flush=force_flush, **kwargs)

    monkeypatch.setattr(ProgressTracker, "update", _capturing_update)

    receipt = run_experiment(
        seed=0,
        rebuild_manifest=True,
        catalog_path=catalog_path,
        manifest_path=manifest_path,
        fixture_dir=fixture_dir,
        use_network=False,
        receipt_path=art / "run_receipt.json",
        mode="full",
        enable_progress=False,
        arms="nanochat",
    )

    assert bpe_counters and bpe_counters[0] == (0, 0)
    assert max_step > 0
    assert max_tokens > 0
    assert receipt.nanochat is not None
    assert int(receipt.nanochat["tokens_processed"]) > 0

    first_seen: list[str] = []
    for name in stages:
        if name in NANOCHAT_SUBSTAGE_ORDER and name not in first_seen:
            first_seen.append(name)
    assert first_seen == list(NANOCHAT_SUBSTAGE_ORDER)

    out = capsys.readouterr().out
    progress_stages = re.findall(r"^PROGRESS stage=(\S+)", out, flags=re.MULTILINE)
    progress_first: list[str] = []
    for name in progress_stages:
        if name in NANOCHAT_SUBSTAGE_ORDER and name not in progress_first:
            progress_first.append(name)
    assert progress_first == list(NANOCHAT_SUBSTAGE_ORDER)


def test_nanochat_trainer_keeps_wall_cap_and_val_interval():
    sig = inspect.signature(train_nanochat_gpt)
    assert sig.parameters["max_wall_seconds"].default == TRANSFORMER_MAX_WALL_SECONDS
    assert TRANSFORMER_MAX_WALL_SECONDS == 3600
    assert sig.parameters["val_every"].default == 50
    assert sig.parameters["on_step"].default is None
    run_src = (ROOT / "gutenberg_experiment" / "pipeline" / "run.py").read_text(
        encoding="utf-8"
    )
    assert "on_step=on_nanochat_step" in run_src
    assert "on_step=on_train_step" in run_src
    bpe_idx = run_src.index('stage="nanochat_bpe"')
    bpe_block = run_src[bpe_idx : bpe_idx + 200]
    assert "step=0" in bpe_block
    assert "tokens_seen=0" in bpe_block
    assert "max_wall_seconds=" not in run_src.split("train_nanochat_gpt(")[1][:400]


def test_progress_line_emits_nanochat_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tracker = ProgressTracker(
        receipt_path=tmp_path / "run_receipt.json",
        started_monotonic=0.0,
        seed=0,
        mode="full",
        git_commit="deadbeef",
        arms=["nanochat"],
    )
    tracker.update(stage="nanochat_bpe", force_flush=True)
    out = capsys.readouterr().out
    assert "PROGRESS stage=nanochat_bpe" in out
    assert "step=" in out
    assert "tokens_seen=" in out
