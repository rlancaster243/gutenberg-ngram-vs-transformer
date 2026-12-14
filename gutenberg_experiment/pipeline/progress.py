"""Experiment progress logging and incremental receipt writes."""

from __future__ import annotations

import json
import signal
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from gutenberg_experiment.pipeline.receipt import git_head, hardware_description

_FLUSH_INTERVAL_SECONDS = 30.0


@dataclass
class RunReceiptPartial:
    git_commit: str
    corpus_manifest_sha256: str
    tokenizer_sha256: str
    seed: int
    hardware: str
    runtime_seconds: float
    tokens_processed: int
    per_book: list[dict[str, Any]]
    pass_bar: dict[str, Any]
    mode: str
    status: str = "running"
    stage: str = "starting"
    last_completed_stage: str | None = None
    train_loss_nats: float | None = None
    train_steps: int | None = None
    stage_peak_rss_mib: dict[str, float] | None = None
    arms: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)


class ProgressTracker:
    """PROGRESS lines on stage change and heartbeat (>= 2 min), plus receipt flush."""

    def __init__(
        self,
        *,
        receipt_path: Path,
        started_monotonic: float,
        seed: int,
        mode: str,
        interval_seconds: float = 120.0,
        git_commit: str | None = None,
        arms: list[str] | None = None,
        hardware: str | None = None,
    ):
        self.receipt_path = receipt_path
        self.started_monotonic = started_monotonic
        self.seed = seed
        self.mode = mode
        self.interval_seconds = interval_seconds
        self._git_commit = git_commit if git_commit is not None else git_head()
        self.arms = list(arms) if arms is not None else []
        self._hardware = hardware
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_flush_mono = 0.0
        self._state: dict[str, Any] = {
            "stage": "starting",
            "step": 0,
            "tokens_seen": 0,
            "train_loss_nats": None,
            "corpus_manifest_sha256": "",
            "tokenizer_sha256": "",
            "per_book": [],
            "pass_bar": {},
            "last_completed_stage": None,
            "status": "running",
            "stage_peak_rss_mib": {},
        }

    def update(self, *, force_flush: bool = False, **kwargs: Any) -> None:
        stage_changed = False
        with self._lock:
            if "stage" in kwargs and kwargs["stage"] != self._state.get("stage"):
                stage_changed = True
            self._state.update(kwargs)
            now = time.monotonic()
            if force_flush or now - self._last_flush_mono >= _FLUSH_INTERVAL_SECONDS:
                self._flush_unlocked()
                self._last_flush_mono = now
        if stage_changed:
            self.log_line()

    def complete_stage(self, stage: str, *, peak_rss_mib: float | None = None) -> None:
        with self._lock:
            self._state["last_completed_stage"] = stage
            if peak_rss_mib is not None:
                peaks = dict(self._state.get("stage_peak_rss_mib", {}))
                peaks[stage] = float(peak_rss_mib)
                self._state["stage_peak_rss_mib"] = peaks
            self._flush_unlocked()
            self._last_flush_mono = time.monotonic()

    def _flush_unlocked(self) -> None:
        elapsed = time.monotonic() - self.started_monotonic
        receipt = RunReceiptPartial(
            git_commit=self._git_commit,
            corpus_manifest_sha256=str(self._state.get("corpus_manifest_sha256", "")),
            tokenizer_sha256=str(self._state.get("tokenizer_sha256", "")),
            seed=self.seed,
            hardware=self._hardware if self._hardware is not None else hardware_description(),
            runtime_seconds=elapsed,
            tokens_processed=int(self._state.get("tokens_seen", 0)),
            per_book=list(self._state.get("per_book", [])),
            pass_bar=dict(self._state.get("pass_bar", {})),
            mode=self.mode,
            status=str(self._state.get("status", "running")),
            stage=str(self._state.get("stage", "starting")),
            last_completed_stage=self._state.get("last_completed_stage"),
            train_loss_nats=self._state.get("train_loss_nats"),
            train_steps=int(self._state["step"]) if self._state.get("step") is not None else None,
            stage_peak_rss_mib=dict(self._state.get("stage_peak_rss_mib", {})) or None,
            arms=list(self.arms) or None,
        )
        receipt.write(self.receipt_path)

    def log_line(self) -> None:
        with self._lock:
            elapsed = time.monotonic() - self.started_monotonic
            loss = self._state.get("train_loss_nats")
            loss_s = f"{loss:.4f}" if isinstance(loss, (int, float)) else "n/a"
            msg = (
                f"PROGRESS stage={self._state.get('stage')} step={self._state.get('step')} "
                f"tokens_seen={self._state.get('tokens_seen')} train_loss_nats={loss_s} "
                f"elapsed_s={elapsed:.1f}"
            )
        print(msg, flush=True)

    def start_heartbeat(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.interval_seconds):
                self.log_line()

        self._thread = threading.Thread(target=loop, name="progress-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def finalize_interrupted(self, reason: str) -> None:
        acquired = self._lock.acquire(timeout=0.05)
        try:
            if acquired:
                self._state["status"] = reason
                self._flush_unlocked()
            else:
                self._write_interrupt_fallback(reason)
        finally:
            if acquired:
                self._lock.release()

    def _write_interrupt_fallback(self, reason: str) -> None:
        """Best-effort receipt when the training loop may hold the lock."""
        elapsed = time.monotonic() - self.started_monotonic
        payload = {
            "git_commit": self._git_commit,
            "corpus_manifest_sha256": "",
            "tokenizer_sha256": "",
            "seed": self.seed,
            "hardware": self._hardware if self._hardware is not None else hardware_description(),
            "runtime_seconds": elapsed,
            "tokens_processed": 0,
            "per_book": [],
            "pass_bar": {},
            "mode": self.mode,
            "status": reason,
            "stage": "interrupted",
            "last_completed_stage": None,
            "train_loss_nats": None,
            "train_steps": None,
            "arms": list(self.arms) or None,
        }
        tmp = self.receipt_path.with_suffix(self.receipt_path.suffix + ".tmp")
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.receipt_path)


def install_signal_handlers(tracker: ProgressTracker, on_shutdown: Callable[[], None] | None = None) -> None:
    def handler(signum: int, _frame: Any) -> None:
        name = "interrupted" if signum == signal.SIGTERM else "error"
        tracker.finalize_interrupted(name)
        tracker.log_line()
        if on_shutdown is not None:
            try:
                on_shutdown()
            except Exception:
                pass
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)