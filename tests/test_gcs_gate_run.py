"""A failing GCS hard gate aborts run_experiment before training; results still package."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from gutenberg_experiment.constants import FIXTURES_DIR
from gutenberg_experiment.pipeline.gcs_upload import GCS_UPLOAD_FAILED
from tests.test_nanochat_progress import _pad_fixture_text, _write_tiny_catalog

ROOT = Path(__file__).resolve().parents[1]


_DRIVER = """
import functools, sys
from pathlib import Path
import gutenberg_experiment.data.manifest as man
import gutenberg_experiment.pipeline.run as run
import gutenberg_experiment.tokenizer.train as tok
import gutenberg_experiment.cli as cli

work, catalog, fixtures, marker = map(Path, sys.argv[1:5])
art = work / "artifacts"
man.MANIFEST_PATH = work / "data" / "corpus_manifest.json"
run.ARTIFACTS_DIR = art
tok.ARTIFACTS_DIR = art

def _spy(*_a, **_k):
    marker.write_text("training started", encoding="utf-8")
    raise AssertionError("training must not start after a failed gate")

run.train_transformer = _spy
# The CLI hardcodes use_network=True and the default catalog; pin offline fixtures.
run.run_experiment = functools.partial(
    run.run_experiment,
    catalog_path=catalog,
    fixture_dir=fixtures,
    use_network=False,
    enable_progress=False,
)
sys.exit(cli.main([
    "run", "--seed", "0", "--rebuild-manifest", "--arms", "transformer",
    "--manifest", str(man.MANIFEST_PATH), "--receipt", str(art / "run_receipt.json"),
]))
"""


def test_failing_gate_exits_nonzero_before_training_and_results_still_package(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    art = work / "artifacts"
    art.mkdir(parents=True)
    catalog = work / "catalog.json"
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    marker = tmp_path / "training_started.marker"
    _write_tiny_catalog(catalog)
    for gid in (90001, 90002, 90003):
        (fixtures / f"{gid}.txt").write_text(
            _pad_fixture_text(FIXTURES_DIR / "canary" / f"{gid}.txt"), encoding="utf-8"
        )

    # Upload script exits 1 (e.g. gsutil failure); gate must abort.
    bad = tmp_path / "upload.sh"
    bad.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "RESULTS_BUCKET": "b",
        "INSTANCE_NAME": "inst",
        "WORKDIR": str(work),
        "GUTENBERG_UPLOAD_SCRIPT": str(bad),
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _DRIVER, str(work), str(catalog), str(fixtures), str(marker)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert GCS_UPLOAD_FAILED in proc.stderr
    assert not marker.exists(), "training started despite failed gate"
    data = json.loads((art / "run_receipt.json").read_text(encoding="utf-8"))
    assert data["status"] == "aborted"
    assert data["abort_reason"] == GCS_UPLOAD_FAILED

    # The shell trap (package_results) then emits RESULTS_B64 containing that receipt.
    out = subprocess.run(
        ["bash", str(ROOT / "scripts" / "package_gcp_results.sh"), str(work)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    begin = out.index("===RESULTS_B64_BEGIN===") + len("===RESULTS_B64_BEGIN===")
    assert out[begin : out.index("===RESULTS_B64_END===")].strip()
