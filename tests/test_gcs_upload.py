"""GCS milestone uploads and the post-preflight hard gate (mocked gsutil; no GCP)."""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from gutenberg_experiment.pipeline.gcs_upload import (
    GCS_UPLOAD_FAILED,
    GcsUploadError,
    gcs_configured,
    upload_gcs_results,
)

ROOT = Path(__file__).resolve().parents[1]


def _fake_script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "upload_gcp_results.sh"
    path.write_text("#!/usr/bin/env bash\nset -uo pipefail\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _env(tmp_path: Path, script: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["RESULTS_BUCKET"] = "myproj-gutenberg-results"
    env["INSTANCE_NAME"] = "gutenberg-exp-1"
    env["WORKDIR"] = str(tmp_path / "work")
    env["STARTUP_LOG"] = str(tmp_path / "gutenberg-startup.log")
    env["GUTENBERG_UPLOAD_SCRIPT"] = str(script)
    (tmp_path / "work" / "artifacts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "gutenberg-startup.log").write_text("PIN=abc\n", encoding="utf-8")
    return env


def _exe(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


# Fake gsutil: objects live in $FAKE_STORE as <instance>_<name>. FAKE_CP_NOSTORE=1
# makes cp "succeed" without storing; FAKE_STAT_HANG=1 makes stat sleep.
_FAKE_GSUTIL = r"""#!/usr/bin/env bash
store="${FAKE_STORE:?}"; mkdir -p "$store"
key() { local p="${1#gs://*/}"; printf '%s' "${p//\//_}"; }
case "$1" in
  cp) [[ "${FAKE_CP_NOSTORE:-}" == 1 ]] || cp "$2" "$store/$(key "$3")"; exit 0 ;;
  stat) [[ "${FAKE_STAT_HANG:-}" == 1 ]] && sleep 60
        [[ -f "$store/$(key "$2")" ]]; exit $? ;;
esac
exit 2
"""

# Fake curl for hosts without gsutil: token endpoint, media upload POST, object GET.
_FAKE_CURL = f"""#!{sys.executable}
import json, os, shutil, sys, urllib.parse
from pathlib import Path
a = sys.argv[1:]
url = next(x for x in a if x.startswith("http"))
store = Path(os.environ["FAKE_STORE"]); store.mkdir(exist_ok=True)
if "metadata.google.internal" in url:
    print(json.dumps({{"access_token": "tok"}})); sys.exit(0)
if os.environ.get("FAKE_STAT_HANG") == "1" and "/storage/v1/b/" in url and "/upload/" not in url:
    import time; time.sleep(60)
if "-X" in a and a[a.index("-X") + 1] == "POST":
    name = urllib.parse.unquote(url.split("name=")[1]).replace("/", "_")
    data = a[a.index("--data-binary") + 1].lstrip("@")
    if os.environ.get("FAKE_CP_NOSTORE") != "1":
        shutil.copy(data, store / name)
    sys.exit(0)
name = urllib.parse.unquote(url.rsplit("/o/", 1)[1]).replace("/", "_")
sys.exit(0 if (store / name).is_file() else 22)
"""


def _install_gsutil(tmp_path: Path, env: dict[str, str]) -> None:
    fake = tmp_path / "fakebin"
    fake.mkdir(exist_ok=True)
    _exe(fake / "gsutil", _FAKE_GSUTIL)
    env["PATH"] = f"{fake}{os.pathsep}{env['PATH']}"
    env["FAKE_STORE"] = str(tmp_path / "store")


def _install_curl_only(tmp_path: Path, env: dict[str, str]) -> None:
    """PATH with a fake curl and the basics, but no gsutil."""
    fake = tmp_path / "nogsutil"
    fake.mkdir(exist_ok=True)
    _exe(fake / "curl", _FAKE_CURL)
    for tool in ("bash", "sleep", "dirname", "cat", "mkdir"):
        found = __import__("shutil").which(tool)
        if found and not (fake / tool).exists():
            (fake / tool).symlink_to(found)
    (fake / "python3").symlink_to(sys.executable)
    env["PATH"] = str(fake)
    env["FAKE_STORE"] = str(tmp_path / "store")


def _real_upload(env: dict[str, str]) -> None:
    # Hermetic: run the real script from a copy whose host-absolute fallbacks
    # (/var/lib/gutenberg, /tmp tarball) point inside the tmp dir.
    tmp = Path(env["WORKDIR"]).parent
    src = (ROOT / "scripts" / "upload_gcp_results.sh").read_text(encoding="utf-8")
    assert "/var/lib/gutenberg/run_receipt.json" in src and "/tmp/gutenberg-results.tar.gz" in src
    src = src.replace("/var/lib/gutenberg/run_receipt.json", str(tmp / "nohost" / "run_receipt.json"))
    src = src.replace("/tmp/gutenberg-results.tar.gz", str(tmp / "nohost" / "results.tar.gz"))
    copy = tmp / "real_upload_gcp_results.sh"
    copy.write_text(src, encoding="utf-8")
    copy.chmod(copy.stat().st_mode | stat.S_IEXEC)
    env["GUTENBERG_UPLOAD_SCRIPT"] = str(copy)
    Path(env["WORKDIR"], "artifacts", "run_receipt.json").write_text("{}", encoding="utf-8")


def _hard(env: dict[str, str], tmp_path: Path) -> Path:
    receipt = tmp_path / "work" / "artifacts" / "abort.json"
    with pytest.raises(GcsUploadError, match=GCS_UPLOAD_FAILED):
        upload_gcs_results(
            milestone="post_preflight", hard_gate=True, environ=env, receipt_path=receipt
        )
    assert json.loads(receipt.read_text())["abort_reason"] == GCS_UPLOAD_FAILED
    return receipt


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize(
    "raw,expected", [(None, 300), ("", 300), ("abc", 300), ("0", 300), ("-5", 300), ("7", 7),
     ("0.5", 1), ("1.2", 2), ("nan", 300), ("inf", 300), ("-inf", 300)]
)
def test_timeout_env_parsing(raw: str | None, expected: int) -> None:
    from gutenberg_experiment.pipeline.gcs_upload import gcs_timeout_seconds

    env = {} if raw is None else {"GUTENBERG_GCS_TIMEOUT_SECONDS": raw}
    assert gcs_timeout_seconds(env) == expected


def _read_pid(path: Path, wait: float = 10.0) -> int:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        try:
            text = path.read_text().strip()
        except OSError:
            text = ""
        if text:
            return int(text)
        time.sleep(0.05)
    raise AssertionError(f"{path} never written")


def _hung_script(tmp_path: Path) -> tuple[Path, Path]:
    pidfile = tmp_path / "child.pid"
    script = _fake_script(tmp_path, f'sleep 60 &\necho $! > "{pidfile}"\nwait\n')
    return script, pidfile


def test_hung_upload_times_out_soft_and_kills_group(tmp_path: Path, capsys) -> None:
    script, pidfile = _hung_script(tmp_path)
    env = _env(tmp_path, script)
    env["GUTENBERG_GCS_TIMEOUT_SECONDS"] = "3"
    t0 = time.monotonic()
    assert upload_gcs_results(milestone="ngram_fit", environ=env) is False
    assert time.monotonic() - t0 < 15
    assert "GCS_UPLOAD milestone=ngram_fit failed timeout=3s" in capsys.readouterr().out
    time.sleep(0.2)
    assert not _alive(_read_pid(pidfile))


def test_hung_upload_times_out_hard_gate(tmp_path: Path) -> None:
    script, pidfile = _hung_script(tmp_path)
    env = _env(tmp_path, script)
    env["GUTENBERG_GCS_TIMEOUT_SECONDS"] = "3"
    t0 = time.monotonic()
    _hard(env, tmp_path)
    assert time.monotonic() - t0 < 15
    time.sleep(0.2)
    assert not _alive(_read_pid(pidfile))


def test_hard_gate_readback_catches_cp_that_stores_nothing(tmp_path: Path, capsys) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 0"))
    _real_upload(env)
    _install_gsutil(tmp_path, env)
    env["FAKE_CP_NOSTORE"] = "1"
    _hard(env, tmp_path)
    assert "readback failed rc=" in capsys.readouterr().out


def test_hard_gate_readback_fails_when_receipt_missing(tmp_path: Path) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 0"))
    _real_upload(env)
    Path(env["WORKDIR"], "artifacts", "run_receipt.json").unlink()  # script skips it
    _install_gsutil(tmp_path, env)
    _hard(env, tmp_path)


def test_hard_gate_readback_ok_with_gsutil(tmp_path: Path, capsys) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 0"))
    _real_upload(env)
    _install_gsutil(tmp_path, env)
    assert upload_gcs_results(milestone="post_preflight", hard_gate=True, environ=env)
    out = capsys.readouterr().out
    assert "milestone=post_preflight readback ok" in out
    assert (tmp_path / "store" / "gutenberg-exp-1_run_receipt.json").is_file()


def test_hung_stat_fails_hard_gate(tmp_path: Path, capsys) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 0"))
    _real_upload(env)
    _install_gsutil(tmp_path, env)
    env["FAKE_STAT_HANG"] = "1"
    env["GUTENBERG_GCS_TIMEOUT_SECONDS"] = "3"
    t0 = time.monotonic()
    _hard(env, tmp_path)
    assert time.monotonic() - t0 < 15
    assert "readback failed timeout=3s" in capsys.readouterr().out


def test_hard_gate_readback_via_curl_without_gsutil(tmp_path: Path) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 0"))
    _real_upload(env)
    _install_curl_only(tmp_path, env)
    assert upload_gcs_results(milestone="post_preflight", hard_gate=True, environ=env)


def test_hard_gate_curl_readback_fails_when_nothing_stored(tmp_path: Path) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 0"))
    _real_upload(env)
    _install_curl_only(tmp_path, env)
    env["FAKE_CP_NOSTORE"] = "1"
    _hard(env, tmp_path)


def test_hung_curl_readback_fails_hard_gate(tmp_path: Path, capsys) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 0"))
    _real_upload(env)
    _install_curl_only(tmp_path, env)
    env["FAKE_STAT_HANG"] = "1"
    env["GUTENBERG_GCS_TIMEOUT_SECONDS"] = "3"
    t0 = time.monotonic()
    _hard(env, tmp_path)
    assert time.monotonic() - t0 < 15
    assert "readback failed timeout=" in capsys.readouterr().out


def test_soft_milestone_does_no_readback(tmp_path: Path, capsys) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 0"))
    _real_upload(env)
    _install_gsutil(tmp_path, env)
    env["FAKE_CP_NOSTORE"] = "1"  # a read-back would fail; soft must not try
    assert upload_gcs_results(milestone="ngram_fit", environ=env) is True
    assert "readback" not in capsys.readouterr().out


def test_gcs_configured_requires_bucket_and_instance() -> None:
    assert gcs_configured({"RESULTS_BUCKET": "b", "INSTANCE_NAME": "i"}) is True
    assert gcs_configured({"RESULTS_BUCKET": "b"}) is False
    assert gcs_configured({"INSTANCE_NAME": "i"}) is False
    assert gcs_configured({}) is False


def test_upload_noop_when_not_on_gcp(tmp_path: Path) -> None:
    env = dict(os.environ)
    env.pop("RESULTS_BUCKET", None)
    env.pop("INSTANCE_NAME", None)
    called = {"n": 0}

    def _fail(*_a, **_k):  # pragma: no cover
        called["n"] += 1
        raise AssertionError("upload script must not run off GCP")

    with patch("gutenberg_experiment.pipeline.gcs_upload.subprocess.run", _fail):
        assert upload_gcs_results(milestone="post_preflight", environ=env) is True
    assert called["n"] == 0


def test_upload_invokes_script_with_prefix_args(tmp_path: Path) -> None:
    script = _fake_script(
        tmp_path,
        'printf "GCS_UPLOAD_FAILURES=0\\n"\nprintf "%s\\n" "$@" > "$0.args"\nexit 0\n',
    )
    env = _env(tmp_path, script)
    assert upload_gcs_results(milestone="transformer_train", environ=env) is True
    args = Path(str(script) + ".args").read_text(encoding="utf-8").splitlines()
    assert args[0] == env["WORKDIR"]
    assert args[1] == "myproj-gutenberg-results"
    assert args[2] == "gutenberg-exp-1"
    assert args[3] == env["STARTUP_LOG"]


def test_soft_upload_failure_does_not_raise(tmp_path: Path) -> None:
    script = _fake_script(tmp_path, 'echo GCS_UPLOAD_FAILURES=1; exit 1\n')
    env = _env(tmp_path, script)
    assert upload_gcs_results(milestone="ngram_fit", hard_gate=False, environ=env) is False


def test_hard_gate_failure_writes_abort_and_raises(tmp_path: Path) -> None:
    script = _fake_script(tmp_path, 'echo GCS_UPLOAD_FAILURES=1; exit 1\n')
    env = _env(tmp_path, script)
    receipt = tmp_path / "work" / "artifacts" / "run_receipt.json"
    with pytest.raises(GcsUploadError, match=GCS_UPLOAD_FAILED):
        upload_gcs_results(
            milestone="post_preflight",
            hard_gate=True,
            environ=env,
            receipt_path=receipt,
            abort_receipt_kwargs={"seed": 42, "git_commit": "a" * 40},
        )
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert data["status"] == "aborted"
    assert data["stage"] == "preflight"
    assert data["abort_reason"] == GCS_UPLOAD_FAILED
    assert data["seed"] == 42


def test_hard_gate_success_does_not_write_abort(tmp_path: Path) -> None:
    script = _fake_script(tmp_path, "exit 0\n")
    env = _env(tmp_path, script)
    _install_gsutil(tmp_path, env)
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "gutenberg-exp-1_run_receipt.json").write_text("{}")
    receipt = tmp_path / "work" / "artifacts" / "run_receipt.json"
    assert (
        upload_gcs_results(
            milestone="post_preflight",
            hard_gate=True,
            environ=env,
            receipt_path=receipt,
        )
        is True
    )
    assert not receipt.exists()


def test_run_experiment_uploads_after_preflight_and_each_arm() -> None:
    text = (ROOT / "gutenberg_experiment" / "pipeline" / "run.py").read_text(encoding="utf-8")
    assert "upload_gcs_results" in text
    preflight_done = text.index('complete_stage("cuda_preflight"')
    hard_gate = text.index("hard_gate=True")
    transformer = text.index('complete_stage("transformer_train"')
    ngram = text.index('complete_stage("ngram_fit"')
    nanochat = text.index('complete_stage("nanochat_train"')
    train_entry = text.index("train_transformer(")
    assert preflight_done < hard_gate < train_entry
    assert hard_gate < transformer
    # After each arm finishes, upload again (not a hard gate).
    after_transformer = text[transformer : transformer + 400]
    after_ngram = text[ngram : ngram + 400]
    after_nanochat = text[nanochat : nanochat + 400]
    assert "upload_gcs_results" in after_transformer
    assert "upload_gcs_results" in after_ngram
    assert "upload_gcs_results" in after_nanochat
    assert "hard_gate=True" not in after_transformer
    assert "hard_gate=True" not in after_ngram
    assert "hard_gate=True" not in after_nanochat


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_interrupt_during_wait_kills_group_and_reraises(tmp_path: Path, exc) -> None:
    pidfile = tmp_path / "child.pid"
    selfpid = tmp_path / "script.pid"
    script = _fake_script(
        tmp_path, f'echo $$ > "{selfpid}"\nsleep 60 &\necho $! > "{pidfile}"\nwait\n'
    )
    env = _env(tmp_path, script)
    env["GUTENBERG_GCS_TIMEOUT_SECONDS"] = "60"

    def _boom(_signum, _frame):
        if not pidfile.exists() or not pidfile.read_text().strip():
            signal.setitimer(signal.ITIMER_REAL, 0.05)  # script not up yet; retry
            return
        raise exc()

    old = signal.signal(signal.SIGALRM, _boom)
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        with pytest.raises(exc):
            upload_gcs_results(milestone="ngram_fit", environ=env)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    time.sleep(0.2)
    assert not _alive(_read_pid(selfpid))
    assert not _alive(_read_pid(pidfile))


def test_exit_124_is_not_reported_as_timeout(tmp_path: Path, capsys) -> None:
    env = _env(tmp_path, _fake_script(tmp_path, "exit 124"))
    assert upload_gcs_results(milestone="ngram_fit", environ=env) is False
    out = capsys.readouterr().out
    assert "failed rc=124" in out and "timeout=" not in out
