"""SIGTERM handling and GCP artifact extraction."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "scripts" / "package_gcp_results.sh"
EXTRACT = ROOT / "scripts" / "extract_gcp_results.sh"


def test_package_partial_receipt_extracts(tmp_path: Path) -> None:
    work = tmp_path / "work"
    (work / "data").mkdir(parents=True)
    (work / "artifacts").mkdir(parents=True)
    manifest = json.dumps({"version": 1, "books": []}, indent=2) + "\n"
    partial_receipt = json.dumps(
        {
            "status": "interrupted",
            "stage": "transformer_train",
            "last_completed_stage": "tokenizer",
            "seed": 42,
        },
        indent=2,
    ) + "\n"
    (work / "data" / "corpus_manifest.json").write_text(manifest, encoding="utf-8")
    (work / "artifacts" / "run_receipt.json").write_text(partial_receipt, encoding="utf-8")

    log_parts = subprocess.check_output(["bash", str(PACKAGE), str(work)], text=True, cwd=ROOT)
    log_path = tmp_path / "serial.log"
    log_path.write_text(
        textwrap.dedent(
            f"""\
            PIN=abc
            EXPERIMENT_EXIT=124
            {log_parts}
            """
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    subprocess.run(["bash", str(EXTRACT), str(log_path), str(out_dir)], check=True, cwd=ROOT)

    got = (out_dir / "artifacts" / "run_receipt.json").read_text(encoding="utf-8")
    data = json.loads(got)
    assert data["status"] == "interrupted"
    assert data["last_completed_stage"] == "tokenizer"


def test_sigterm_via_install_signal_handlers_under_timeout(tmp_path: Path) -> None:
    """Real install_signal_handlers path: timeout sends SIGTERM, receipt + RESULTS extract."""
    work = tmp_path / "work"
    receipt_path = work / "artifacts" / "run_receipt.json"
    script = tmp_path / "sigterm_child.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import signal
            import time
            from pathlib import Path

            from gutenberg_experiment.pipeline.progress import ProgressTracker, install_signal_handlers

            work = Path({str(work)!r})
            receipt = work / "artifacts" / "run_receipt.json"
            receipt.parent.mkdir(parents=True, exist_ok=True)
            (work / "data").mkdir(parents=True, exist_ok=True)
            (work / "data" / "corpus_manifest.json").write_text('{{"books":[]}}\\n', encoding="utf-8")

            tracker = ProgressTracker(
                receipt_path=receipt,
                started_monotonic=time.monotonic(),
                seed=7,
                mode="full",
                git_commit="deadbeef",
            )
            install_signal_handlers(tracker)
            tracker.update(stage="transformer_train", step=1, tokens_seen=128, force_flush=True)
            while True:
                time.sleep(0.2)
            """
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        ["timeout", "--signal=TERM", "--kill-after=2", "3", "python3", str(script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode in (124, 143, 128 + signal.SIGTERM), proc.stderr
    assert receipt_path.is_file(), proc.stderr
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["status"] == "interrupted"
    assert data["git_commit"] == "deadbeef"

    log_parts = subprocess.check_output(["bash", str(PACKAGE), str(work)], text=True, cwd=ROOT)
    log_path = tmp_path / "serial.log"
    log_path.write_text(f"EXPERIMENT_EXIT={proc.returncode}\n{log_parts}", encoding="utf-8")
    out_dir = tmp_path / "extracted"
    subprocess.run(["bash", str(EXTRACT), str(log_path), str(out_dir)], check=True, cwd=ROOT)
    assert json.loads((out_dir / "artifacts" / "run_receipt.json").read_text())["status"] == "interrupted"