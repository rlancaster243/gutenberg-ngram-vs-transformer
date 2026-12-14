"""Unit tests for receipt.git_head (GCP archive has no .git)."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from gutenberg_experiment.pipeline.receipt import git_head

_VALID_SHA = "52901d70da090068d683b6f6a0da1b0f88702ba2"
_GIT_SHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def test_git_head_prefers_valid_env_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUTENBERG_GIT_COMMIT", _VALID_SHA)

    def fail_git(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("git rev-parse must not run when env SHA is valid")

    monkeypatch.setattr(subprocess, "check_output", fail_git)
    assert git_head() == _VALID_SHA


@pytest.mark.parametrize(
    "bad_env",
    [
        "",
        "short",
        "52901D70DA090068D683B6F6A0DA1B0F88702BA2",  # uppercase
        "g" * 40,
        _VALID_SHA + "0",
    ],
)
def test_git_head_malformed_env_falls_back_to_git(
    monkeypatch: pytest.MonkeyPatch, bad_env: str
) -> None:
    monkeypatch.setenv("GUTENBERG_GIT_COMMIT", bad_env)

    with patch.object(
        subprocess,
        "check_output",
        return_value=_GIT_SHA + "\n",
    ) as mock_git:
        assert git_head() == _GIT_SHA
        mock_git.assert_called_once_with(["git", "rev-parse", "HEAD"], text=True)


def test_git_head_unknown_without_git_or_valid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUTENBERG_GIT_COMMIT", raising=False)

    def fail_git(*_args: object, **_kwargs: object) -> str:
        raise subprocess.CalledProcessError(1, "git")

    monkeypatch.setattr(subprocess, "check_output", fail_git)
    assert git_head() == "unknown"