"""CLI abort-receipt writer (no torch import required)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_receipt_abort_cli_writes_runtime_fields(tmp_path: Path) -> None:
    dest = tmp_path / "run_receipt.json"
    env = dict(os.environ)
    env["GUTENBERG_IMAGE"] = "projects/debian-cloud/global/images/debian-12-bookworm-v20251210"
    env["SEED"] = "7"
    env.pop("GUTENBERG_FETCH_IMAGE_METADATA", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gutenberg_experiment.pipeline.receipt",
            "abort",
            "--reason",
            "NVIDIA driver not ready (nvidia-smi failed)",
            "--path",
            str(dest),
            "--seed",
            "7",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(dest.read_text(encoding="utf-8"))
    assert data["status"] == "aborted"
    assert data["stage"] == "preflight"
    assert "NVIDIA driver not ready" in data["abort_reason"]
    assert data["image"] == env["GUTENBERG_IMAGE"]
    assert data["python_version"]
    assert data["seed"] == 7
    assert "ABORT_RECEIPT" in proc.stdout
