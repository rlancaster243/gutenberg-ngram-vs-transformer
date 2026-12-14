"""Fail fast if the interpreter is older than pyproject.toml requires-python."""

from __future__ import annotations

import sys

MIN_PYTHON = (3, 11)


def python_is_supported(
    version_info: tuple[int, ...] | sys.version_info = sys.version_info,
) -> bool:
    return (int(version_info[0]), int(version_info[1])) >= MIN_PYTHON


def require_python_311(
    version_info: tuple[int, ...] | sys.version_info = sys.version_info,
) -> None:
    if python_is_supported(version_info):
        micro = int(version_info[2]) if len(version_info) > 2 else 0
        print(
            f"PYTHON_VERSION={int(version_info[0])}.{int(version_info[1])}.{micro}",
            flush=True,
        )
        return
    micro = int(version_info[2]) if len(version_info) > 2 else 0
    v = f"{int(version_info[0])}.{int(version_info[1])}.{micro}"
    raise SystemExit(f"error: python3 {v} is older than 3.11 (required by pyproject.toml)")


def main() -> int:
    require_python_311()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
