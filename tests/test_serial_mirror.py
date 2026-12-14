"""Behavioral serial-logger tests: reopen-per-write must survive a pty hangup."""

from __future__ import annotations

import os
import pty
import select
import stat
import subprocess
import time
from pathlib import Path

from tests.test_run_gcp_launcher import _dry_run, _section

ROOT = Path(__file__).resolve().parents[1]


def _extract_bash_function(script: str, name: str) -> str:
    needle = f"{name}()"
    start = script.index(needle)
    brace = script.index("{", start)
    depth = 0
    for i, ch in enumerate(script[brace:], brace):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return script[start : i + 1]
    raise ValueError(f"unclosed function {name}")


def _startup_serial_helpers() -> str:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    write_fn = _extract_bash_function(startup, "gutenberg_serial_write")
    attach_fn = _extract_bash_function(startup, "gutenberg_attach_serial_mirror")
    return write_fn + "\n" + attach_fn + "\n"


def _drain(fd: int, *, timeout: float = 2.0, stop_when: bytes | None = None) -> bytes:
    buf = b""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        ready, _, _ = select.select([fd], [], [], max(0.05, remaining))
        if not ready:
            if stop_when is not None and stop_when in buf:
                return buf
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        buf += chunk
        if stop_when is not None and stop_when in buf:
            return buf
    return buf


def test_serial_write_reopens_and_survives_pty_hangup(tmp_path: Path) -> None:
    """A hangup/EIO on the serial device must not stop later writes (or the local log)."""
    helpers = _startup_serial_helpers()
    master_fd, slave_fd = pty.openpty()
    proc: subprocess.Popen[str] | None = None
    try:
        serial_link = tmp_path / "ttyS0"
        os.symlink(os.ttyname(slave_fd), serial_link)
        log = tmp_path / "gutenberg-startup.log"
        gate = tmp_path / "hungup"
        script = tmp_path / "writer.sh"
        script.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"STARTUP_LOG='{log}'\n"
            f"GUTENBERG_SERIAL_DEV='{serial_link}'\n"
            f"{helpers}"
            "gutenberg_attach_serial_mirror \"${STARTUP_LOG}\"\n"
            "echo before-hangup\n"
            f"until [[ -f '{gate}' ]]; do sleep 0.05; done\n"
            "echo after-hangup\n"
            "echo still-going\n",
            encoding="utf-8",
        )
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        proc = subprocess.Popen(
            ["bash", str(script)],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        before = _drain(master_fd, timeout=5.0, stop_when=b"before-hangup")
        assert b"before-hangup" in before, before

        os.close(master_fd)
        os.close(slave_fd)
        master_fd = -1
        slave_fd = -1

        master2, slave2 = pty.openpty()
        master_fd, slave_fd = master2, slave2
        serial_link.unlink()
        os.symlink(os.ttyname(slave_fd), serial_link)
        gate.write_text("1\n", encoding="utf-8")

        later = _drain(master_fd, timeout=5.0, stop_when=b"still-going")
        rc = proc.wait(timeout=8)
        assert rc == 0, proc.stderr.read() if proc.stderr else ""
        assert b"after-hangup" in later, later
        assert b"still-going" in later, later
        local = log.read_text(encoding="utf-8")
        assert "before-hangup" in local
        assert "after-hangup" in local
        assert "still-going" in local
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        if master_fd >= 0:
            os.close(master_fd)
        if slave_fd >= 0:
            os.close(slave_fd)


def test_startup_does_not_use_long_lived_tee_to_ttys0() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "tee /dev/ttyS0" not in startup
    assert "tee -a /dev/ttyS0" not in startup
    assert "tee -a \"${STARTUP_LOG}\" /dev/ttyS0" not in startup
    assert "gutenberg_serial_write" in startup
    assert "gutenberg_attach_serial_mirror" in startup
    # Reopen per write: redirect to the device inside the writer, not a held fd.
    write_fn = _extract_bash_function(startup, "gutenberg_serial_write")
    compact = write_fn.replace(" ", "")
    assert ">\"${dev}\"" in compact or ">\"${DEV}\"" in compact or ">/dev/ttyS0" in compact
    assert "exec 3>" not in write_fn
    assert "|| true" in write_fn


def test_apt_lines_queue_until_serial_ready_then_replay_and_follow(tmp_path: Path) -> None:
    """apt lock-wait lines reach serial only after stop+mask, in order, none lost."""
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    fns = "\n".join(
        _extract_bash_function(startup, n)
        for n in ("gutenberg_serial_write", "apt_log", "apt_serial_ready")
    )
    # A FIFO stands in for the tty (a regular file would be truncated per reopen). The
    # reader opens it read-write so it never sees EOF between writers (no lost lines).
    dev = tmp_path / "ttyS0"
    seen = tmp_path / "serial.out"
    os.mkfifo(dev)
    out = subprocess.run(
        [
            "bash",
            "-c",
            "set -euo pipefail\n"
            f"cat 0<>'{dev}' >>'{seen}' 2>/dev/null &\nreader=$!\n"
            "trap 'kill ${reader}' EXIT\n"
            f": >'{seen}'\n"
            f"GUTENBERG_SERIAL_DEV='{dev}'\n"
            "APT_SERIAL_READY=0\nAPT_SERIAL_BACKLOG=()\n"
            f"{fns}\n"
            "apt_log 'APT_DAILY_DISABLE begin'\n"
            "sleep 0.3\n"
            f"[[ ! -s '{seen}' ]] || {{ echo early-serial-write; exit 9; }}\n"
            "apt_serial_ready\n"
            "apt_log 'APT_LOCK wait begin'\n"
            "apt_log 'APT_LOCK wait ok'\n"
            f"for _ in $(seq 50); do [[ $(wc -l <'{seen}') -ge 3 ]] && break; sleep 0.1; done\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    wanted = ["APT_DAILY_DISABLE begin", "APT_LOCK wait begin", "APT_LOCK wait ok"]
    assert seen.read_text(encoding="utf-8").splitlines() == wanted
    assert out.stdout.splitlines() == wanted
    # ready (stop+mask done) is signalled only after the mask command in the real script.
    disable = _extract_bash_function(startup, "disable_unattended_apt")
    assert disable.index("systemctl mask") < disable.index("apt_serial_ready")
    assert disable.index("apt_serial_ready") < disable.index("wait_for_apt_locks")
