"""Upload experiment artifacts to GCS at run milestones (GCP VM only)."""

from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any, Mapping

from gutenberg_experiment.pipeline.receipt import write_abort_receipt

GCS_UPLOAD_FAILED = "gcs_upload_failed"
DEFAULT_TIMEOUT_SECONDS = 300
TIMEOUT_RC = 124
_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
)


class GcsUploadError(RuntimeError):
    """Hard-gate GCS upload failed; training must not start."""


def gcs_configured(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return bool(env.get("RESULTS_BUCKET") and env.get("INSTANCE_NAME"))


def gcs_timeout_seconds(environ: Mapping[str, str] | None = None) -> int:
    """Per-call timeout from GUTENBERG_GCS_TIMEOUT_SECONDS; invalid or <=0 -> 300."""
    env = os.environ if environ is None else environ
    try:
        value = math.ceil(float(env.get("GUTENBERG_GCS_TIMEOUT_SECONDS", "")))
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def _run_group(cmd: list[str], timeout: int, env: Mapping[str, str]) -> tuple[int, bool]:
    """Run ``cmd`` in its own session; return ``(rc, timed_out)``.

    The whole process group is SIGKILLed on timeout and on any interruption
    (SIGTERM-handler SystemExit, KeyboardInterrupt), which is then re-raised.
    """
    proc = subprocess.Popen(cmd, env=dict(env), start_new_session=True)
    try:
        return int(proc.wait(timeout=timeout)), False
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        return TIMEOUT_RC, True
    except BaseException:
        _kill_group(proc)
        raise


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _readback_receipt(env: Mapping[str, str], timeout: int) -> tuple[int, bool]:
    """Confirm gs://BUCKET/INSTANCE/run_receipt.json exists (gsutil stat, else curl)."""
    bucket, instance = env["RESULTS_BUCKET"], env["INSTANCE_NAME"]
    obj = f"{instance}/run_receipt.json"
    path = env.get("PATH")
    if shutil.which("gsutil", path=path):
        return _run_group(["gsutil", "stat", f"gs://{bucket}/{obj}"], timeout, env)
    # Mirror scripts/upload_gcp_results.sh: metadata-server token + GCS JSON API.
    encoded = urllib.parse.quote(obj, safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded}"
    snippet = (
        f'set -o pipefail; token="$(curl -sf --max-time {timeout} -H "Metadata-Flavor: Google" '
        f'"{_METADATA_TOKEN_URL}" | python3 -c "import sys, json; '
        f'print(json.load(sys.stdin)[\'access_token\'])")" || exit 1; '
        f'curl -sf --max-time {timeout} -H "Authorization: Bearer ${{token}}" "$1" >/dev/null'
    )
    return _run_group(["bash", "-c", snippet, "gcs-readback", url], timeout, env)


def upload_gcs_results(
    *,
    hard_gate: bool = False,
    milestone: str = "",
    environ: Mapping[str, str] | None = None,
    receipt_path: Path | None = None,
    abort_receipt_kwargs: dict[str, Any] | None = None,
) -> bool:
    """Copy artifacts to ``gs://$RESULTS_BUCKET/$INSTANCE_NAME/`` when configured.

    Returns True on success (including a local no-op). On hard-gate failure,
    writes an abort receipt with reason ``gcs_upload_failed`` and raises
    :class:`GcsUploadError` so training does not start.
    """
    env = os.environ if environ is None else environ
    label = milestone or "unspecified"
    print(f"GCS_UPLOAD milestone={label} begin", flush=True)
    if not gcs_configured(env):
        print(f"GCS_UPLOAD milestone={label} skipped", flush=True)
        return True

    workdir = env.get("WORKDIR") or str(Path.cwd())
    script = env.get("GUTENBERG_UPLOAD_SCRIPT") or str(
        Path(workdir) / "scripts" / "upload_gcp_results.sh"
    )
    cmd = [
        "bash",
        script,
        workdir,
        env["RESULTS_BUCKET"],
        env["INSTANCE_NAME"],
    ]
    startup_log = env.get("STARTUP_LOG") or ""
    if startup_log:
        cmd.append(startup_log)

    timeout = gcs_timeout_seconds(env)
    rc, timed_out = 1, False
    if Path(script).is_file():
        rc, timed_out = _run_group(cmd, timeout, env)
    else:
        print(f"GCS_UPLOAD milestone={label} missing_script={script}", flush=True)

    ok = rc == 0
    if timed_out:
        print(f"GCS_UPLOAD milestone={label} failed timeout={timeout}s", flush=True)
    elif not ok:
        print(f"GCS_UPLOAD milestone={label} failed rc={rc}", flush=True)
    elif hard_gate:
        # The script silently skips missing local files, so rc=0 alone proves nothing.
        rrc, rto = _readback_receipt(env, timeout)
        if rrc == 0:
            print(f"GCS_UPLOAD milestone={label} readback ok", flush=True)
        else:
            ok = False
            detail = f"timeout={timeout}s" if rto else f"rc={rrc}"
            print(f"GCS_UPLOAD milestone={label} readback failed {detail}", flush=True)

    if ok:
        print(f"GCS_UPLOAD milestone={label} ok", flush=True)
        return True
    if not hard_gate:
        return False

    dest = (
        Path(receipt_path)
        if receipt_path is not None
        else Path(workdir) / "artifacts" / "run_receipt.json"
    )
    write_abort_receipt(dest, reason=GCS_UPLOAD_FAILED, **(abort_receipt_kwargs or {}))
    raise GcsUploadError(GCS_UPLOAD_FAILED)
