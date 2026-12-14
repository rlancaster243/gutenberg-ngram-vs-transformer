"""GCS results helpers, upload, and fetch (mocked gcloud/gsutil; no GCP)."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPERS = ROOT / "scripts" / "gcp_helpers.sh"
UPLOAD = ROOT / "scripts" / "upload_gcp_results.sh"
FETCH = ROOT / "scripts" / "fetch_results.sh"


def _fake_bin(tmp_path: Path, name: str, body: str) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    path = bin_dir / name
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return bin_dir


def _source_helpers(tmp_path: Path, snippet: str, *, extra_bin: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if extra_bin is not None:
        env["PATH"] = f"{extra_bin}{os.pathsep}{env.get('PATH', '')}"
    script = tmp_path / "run.sh"
    script.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\nsource {HELPERS}\n{snippet}\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return subprocess.run(
        ["bash", str(script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_results_bucket_name_is_project_suffix(tmp_path: Path) -> None:
    proc = _source_helpers(
        tmp_path,
        "gutenberg_results_bucket my-proj; gutenberg_results_prefix my-proj gutenberg-exp-1",
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert "my-proj-gutenberg-results" in lines[0]
    assert lines[1] == "gs://my-proj-gutenberg-results/gutenberg-exp-1"


def test_ensure_results_bucket_skips_create_when_present(tmp_path: Path) -> None:
    log = tmp_path / "gcloud.log"
    bin_dir = _fake_bin(
        tmp_path,
        "gcloud",
        f"""
echo "$@" >> '{log}'
if [[ "${{1:-}} ${{2:-}} ${{3:-}}" == "storage buckets describe" ]]; then
  exit 0
fi
if [[ "${{1:-}} ${{2:-}} ${{3:-}}" == "storage buckets create" ]]; then
  echo CREATE >&2
  exit 1
fi
exit 0
""",
    )
    proc = _source_helpers(
        tmp_path,
        "ensure_gutenberg_results_bucket myproj us-central1",
        extra_bin=bin_dir,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "gs://myproj-gutenberg-results"
    logged = log.read_text(encoding="utf-8")
    assert "storage buckets describe" in logged
    assert "storage buckets create" not in logged
    assert "storage buckets update" in logged
    assert "--public-access-prevention" in logged
    assert "allUsers" not in logged
    assert "allAuthenticatedUsers" not in logged


def test_ensure_results_bucket_creates_when_missing(tmp_path: Path) -> None:
    log = tmp_path / "gcloud.log"
    bin_dir = _fake_bin(
        tmp_path,
        "gcloud",
        f"""
echo "$@" >> '{log}'
if [[ "${{1:-}} ${{2:-}} ${{3:-}}" == "storage buckets describe" ]]; then
  exit 1
fi
if [[ "${{1:-}} ${{2:-}} ${{3:-}}" == "storage buckets create" ]]; then
  exit 0
fi
exit 0
""",
    )
    proc = _source_helpers(
        tmp_path,
        "ensure_gutenberg_results_bucket myproj europe-west4",
        extra_bin=bin_dir,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "gs://myproj-gutenberg-results"
    logged = log.read_text(encoding="utf-8")
    assert "storage buckets describe" in logged
    assert "storage buckets create" in logged
    assert "--location=europe-west4" in logged
    assert "--uniform-bucket-level-access" in logged
    assert "--public-access-prevention" in logged
    assert "allUsers" not in logged
    assert "--predefined-acl" not in logged


def test_resolve_image_from_family_normalizes_selflink(tmp_path: Path) -> None:
    bin_dir = _fake_bin(
        tmp_path,
        "gcloud",
        """
if [[ "${1:-} ${2:-} ${3:-}" == "compute images describe-from-family" ]]; then
  echo "https://www.googleapis.com/compute/v1/projects/debian-cloud/global/images/debian-12-bookworm-v20251210"
  exit 0
fi
exit 1
""",
    )
    proc = _source_helpers(
        tmp_path,
        "resolve_image_from_family debian-12 debian-cloud",
        extra_bin=bin_dir,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "projects/debian-cloud/global/images/debian-12-bookworm-v20251210"


def test_upload_gcp_results_with_mocked_gsutil(tmp_path: Path) -> None:
    log = tmp_path / "gsutil.log"
    copied = tmp_path / "copied"
    copied.mkdir()
    bin_dir = _fake_bin(
        tmp_path,
        "gsutil",
        f"""
echo "$@" >> '{log}'
src="$2"
dest="$3"
# dest is gs://bucket/instance/name — record the object name
echo "$dest" >> '{copied}/objects.txt'
cp "$src" '{copied}/'"$(basename "$dest")"
""",
    )
    work = tmp_path / "work"
    (work / "artifacts").mkdir(parents=True)
    (work / "data").mkdir(parents=True)
    (work / "artifacts" / "run_receipt.json").write_text('{"status":"aborted"}\n', encoding="utf-8")
    (work / "data" / "corpus_manifest.json").write_text("{}\n", encoding="utf-8")
    startup_log = tmp_path / "gutenberg-startup.log"
    startup_log.write_text("PIN=abc\n", encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        ["bash", str(UPLOAD), str(work), "myproj-gutenberg-results", "gutenberg-exp-1", str(startup_log)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    objects = (copied / "objects.txt").read_text(encoding="utf-8")
    assert "gs://myproj-gutenberg-results/gutenberg-exp-1/run_receipt.json" in objects
    assert "gs://myproj-gutenberg-results/gutenberg-exp-1/corpus_manifest.json" in objects
    assert "gs://myproj-gutenberg-results/gutenberg-exp-1/gutenberg-startup.log" in objects
    assert "allUsers" not in log.read_text(encoding="utf-8")
    assert "acl" not in log.read_text(encoding="utf-8").lower()
    assert "GCS_UPLOAD_FAILURES=0" in proc.stdout
    assert "GCS_UPLOAD done" not in proc.stdout


def test_upload_tries_every_object_and_exits_nonzero_on_failure(tmp_path: Path) -> None:
    """set -e must not abort the loop: a failed object still lets later copies run."""
    log = tmp_path / "gsutil.log"
    copied = tmp_path / "copied"
    copied.mkdir()
    bin_dir = _fake_bin(
        tmp_path,
        "gsutil",
        f"""
echo "$@" >> '{log}'
src="$2"
dest="$3"
echo "$dest" >> '{copied}/objects.txt'
if [[ "$dest" == *run_receipt.json ]]; then
  echo FAIL_RECEIPT >&2
  exit 1
fi
cp "$src" '{copied}/'"$(basename "$dest")"
""",
    )
    work = tmp_path / "work"
    (work / "artifacts").mkdir(parents=True)
    (work / "data").mkdir(parents=True)
    (work / "artifacts" / "run_receipt.json").write_text('{"status":"aborted"}\n', encoding="utf-8")
    (work / "data" / "corpus_manifest.json").write_text("{}\n", encoding="utf-8")
    (work / "artifacts" / "tokenizer").mkdir(parents=True)
    (work / "artifacts" / "tokenizer" / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    startup_log = tmp_path / "gutenberg-startup.log"
    startup_log.write_text("PIN=abc\n", encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        ["bash", str(UPLOAD), str(work), "myproj-gutenberg-results", "gutenberg-exp-1", str(startup_log)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, proc.stdout + proc.stderr
    combined = proc.stdout + proc.stderr
    assert "GCS_UPLOAD_FAILURES=1" in combined
    assert "GCS_UPLOAD done" not in proc.stdout
    objects = (copied / "objects.txt").read_text(encoding="utf-8")
    assert "run_receipt.json" in objects
    assert "corpus_manifest.json" in objects
    assert "tokenizer.json" in objects
    assert "gutenberg-startup.log" in objects
    assert (copied / "corpus_manifest.json").is_file()
    assert (copied / "gutenberg-startup.log").is_file()
    assert not (copied / "run_receipt.json").exists()


def test_upload_and_helpers_are_not_public(tmp_path: Path) -> None:
    for path in (HELPERS, UPLOAD, FETCH):
        text = path.read_text(encoding="utf-8")
        assert "allUsers" not in text
        assert "allAuthenticatedUsers" not in text
        assert "predefined-acl" not in text
        assert "iam ch" not in text
    helpers = HELPERS.read_text(encoding="utf-8")
    assert "--public-access-prevention" in helpers


def test_fetch_results_downloads_prefix_with_mocked_gsutil(tmp_path: Path) -> None:
    log = tmp_path / "gsutil.log"
    out = tmp_path / "out"
    bin_dir = _fake_bin(
        tmp_path,
        "gsutil",
        f"""
echo "$@" >> '{log}'
dest="${{@: -1}}"
mkdir -p "$dest"
printf '%s\\n' '{{"status":"complete"}}' > "$dest/run_receipt.json"
printf 'log\\n' > "$dest/gutenberg-startup.log"
""",
    )
    # gcloud is not needed when PROJECT_ID is set.
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["PROJECT_ID"] = "myproj"
    proc = subprocess.run(
        ["bash", str(FETCH), "gutenberg-exp-9", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    logged = log.read_text(encoding="utf-8")
    assert "gs://myproj-gutenberg-results/gutenberg-exp-9/*" in logged
    assert (out / "run_receipt.json").is_file()
    assert (out / "gutenberg-startup.log").is_file()
    assert "allUsers" not in logged


def test_fetch_results_requires_instance() -> None:
    proc = subprocess.run(
        ["bash", str(FETCH)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "INSTANCE" in proc.stderr or "usage" in proc.stderr.lower()


def test_fetch_results_requires_project_id(tmp_path: Path) -> None:
    bin_dir = _fake_bin(
        tmp_path,
        "gcloud",
        'echo "(unset)"',
    )
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env.pop("PROJECT_ID", None)
    proc = subprocess.run(
        ["bash", str(FETCH), "gutenberg-exp-9", str(tmp_path / "out")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "PROJECT_ID" in proc.stderr
