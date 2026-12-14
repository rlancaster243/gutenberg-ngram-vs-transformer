"""Round-trip test for scripts/extract_gcp_results.sh (no GCP)."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRACT_SCRIPT = ROOT / "scripts" / "extract_gcp_results.sh"


def _fake_serial_log(manifest_body: str, receipt_body: str) -> str:
    payload = {
        "data/corpus_manifest.json": manifest_body,
        "artifacts/run_receipt.json": receipt_body,
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, text in payload.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        "noise before\n"
        "EXPERIMENT_EXIT=0\n"
        "===RESULTS_B64_BEGIN===\n"
        f"{b64}\n"
        "===RESULTS_B64_END===\n"
        "noise after\n"
    )


def test_extract_gcp_results_crlf_and_duplicate_prefixed_markers(tmp_path: Path) -> None:
    manifest = json.dumps({"books": [{"g": 1}]}, indent=2) + "\n"
    receipt = json.dumps({"seed": 7}, indent=2) + "\n"
    log_path = tmp_path / "serial_crlf.log"
    base = _fake_serial_log(manifest, receipt)
    # CRLF as on GCE serial port; duplicate begin/end with metadata-runner prefix after first block.
    crlf = base.replace("\n", "\r\n")
    crlf += (
        "2025-12-13T03:00:00+00:00 google_metadata_script_runner[1]: "
        "===RESULTS_B64_BEGIN===\r\n"
        "ZGF0YQo=\r\n"
        "2025-12-13T03:00:01+00:00 google_metadata_script_runner[1]: "
        "===RESULTS_B64_END===\r\n"
    )
    log_path.write_bytes(crlf.encode("utf-8"))
    out_dir = tmp_path / "crlf_out"
    subprocess.run(
        ["bash", str(EXTRACT_SCRIPT), str(log_path), str(out_dir)],
        check=True,
        cwd=ROOT,
    )
    assert (out_dir / "data" / "corpus_manifest.json").read_text(encoding="utf-8") == manifest
    assert (out_dir / "artifacts" / "run_receipt.json").read_text(encoding="utf-8") == receipt


def test_extract_gcp_results_round_trip(tmp_path: Path) -> None:
    manifest = json.dumps({"books": []}, indent=2) + "\n"
    receipt = json.dumps({"seed": 42}, indent=2) + "\n"
    log_path = tmp_path / "serial.log"
    log_path.write_text(_fake_serial_log(manifest, receipt), encoding="utf-8")
    out_dir = tmp_path / "out"

    subprocess.run(
        ["bash", str(EXTRACT_SCRIPT), str(log_path), str(out_dir)],
        check=True,
        cwd=ROOT,
    )

    assert (out_dir / "data" / "corpus_manifest.json").read_text(encoding="utf-8") == manifest
    assert (out_dir / "artifacts" / "run_receipt.json").read_text(encoding="utf-8") == receipt