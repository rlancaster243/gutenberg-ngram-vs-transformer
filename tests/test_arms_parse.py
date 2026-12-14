import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from gutenberg_experiment.pipeline.arms import VALID_ARMS, parse_arms
from gutenberg_experiment.pipeline.progress import ProgressTracker
from gutenberg_experiment.pipeline.receipt import RunReceipt, results_metadata_block

ROOT = Path(__file__).resolve().parents[1]


def test_parse_arms_all():
    assert parse_arms("all") == {"transformer", "ngram", "nanochat"}
    assert parse_arms("ALL") == set(VALID_ARMS)
    assert parse_arms(" all ") == set(VALID_ARMS)


def test_parse_arms_unset_default_matches_all():
    """run_experiment.sh / run_gcp.sh use ARMS:-all; the parser treats all as every valid arm."""
    assert parse_arms("all") == VALID_ARMS


def test_parse_arms_subset():
    assert parse_arms("nanochat,ngram") == {"nanochat", "ngram"}
    assert parse_arms(" ngram , nanochat ") == {"nanochat", "ngram"}
    assert parse_arms("transformer") == {"transformer"}


def test_parse_arms_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown arms"):
        parse_arms("nanochat,linear")
    with pytest.raises(ValueError, match="Unknown arms"):
        parse_arms("lstm")


def test_parse_arms_rejects_empty():
    with pytest.raises(ValueError, match="At least one arm"):
        parse_arms("")
    with pytest.raises(ValueError, match="At least one arm"):
        parse_arms(" , , ")


def test_run_reexports_parse_arms():
    text = (ROOT / "gutenberg_experiment" / "pipeline" / "run.py").read_text(encoding="utf-8")
    assert "from gutenberg_experiment.pipeline.arms import parse_arms" in text


def test_run_experiment_defaults_arms_to_all():
    text = (ROOT / "scripts" / "run_experiment.sh").read_text(encoding="utf-8")
    assert 'ARMS="${ARMS:-all}"' in text
    assert '--arms "$ARMS"' in text
    assert '--device "$GUTENBERG_DEVICE"' in text


def test_arms_cli_accepts_all_and_subset():
    all_out = subprocess.run(
        [sys.executable, "-m", "gutenberg_experiment.pipeline.arms", "all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert all_out.stdout.strip() == "nanochat,ngram,transformer"
    subset = subprocess.run(
        [sys.executable, "-m", "gutenberg_experiment.pipeline.arms", "ngram,nanochat"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert subset.stdout.strip() == "nanochat,ngram"


def test_arms_cli_rejects_unknown():
    proc = subprocess.run(
        [sys.executable, "-m", "gutenberg_experiment.pipeline.arms", "linear"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Unknown arms" in proc.stderr
    assert "linear" in proc.stderr


def test_run_receipt_records_requested_arms() -> None:
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "run_receipt.json"
        receipt = RunReceipt(
            git_commit="a" * 40,
            corpus_manifest_sha256="b" * 64,
            tokenizer_sha256="c" * 64,
            seed=42,
            hardware="cpu:test",
            runtime_seconds=1.0,
            tokens_processed=0,
            per_book=[],
            pass_bar={},
            mode="full",
            arms=["nanochat", "ngram"],
        )
        receipt.write(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["arms"] == ["nanochat", "ngram"]
        assert "arms=nanochat,ngram" in results_metadata_block(receipt)


def test_progress_tracker_records_arms() -> None:
    with TemporaryDirectory() as tmp:
        receipt = Path(tmp) / "run_receipt.json"
        tracker = ProgressTracker(
            receipt_path=receipt,
            started_monotonic=0.0,
            seed=7,
            mode="full",
            git_commit="deadbeef",
            arms=["ngram", "nanochat"],
        )
        tracker.update(stage="starting", force_flush=True)
        data = json.loads(receipt.read_text(encoding="utf-8"))
        assert data["arms"] == ["ngram", "nanochat"]
