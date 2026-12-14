"""Python 3.11+ guard used by GCP startup."""

from __future__ import annotations

import pytest

from gutenberg_experiment.pipeline.python_version import (
    MIN_PYTHON,
    python_is_supported,
    require_python_311,
)


def test_minimum_is_3_11() -> None:
    assert MIN_PYTHON == (3, 11)
    assert python_is_supported((3, 11, 0))
    assert python_is_supported((3, 12, 3))
    assert python_is_supported((4, 0, 0))
    assert not python_is_supported((3, 10, 14))
    assert not python_is_supported((3, 9, 0))
    assert not python_is_supported((2, 7, 18))


def test_require_python_311_exits_with_clear_message() -> None:
    with pytest.raises(SystemExit, match="older than 3.11") as exc:
        require_python_311((3, 10, 12))
    assert "3.10.12" in str(exc.value)


def test_require_python_311_accepts_current_interpreter() -> None:
    require_python_311()
