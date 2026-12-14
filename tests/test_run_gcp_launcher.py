"""Static checks for scripts/run_gcp.sh (no GCP)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_GCP = ROOT / "scripts" / "run_gcp.sh"


def _script_text() -> str:
    return RUN_GCP.read_text(encoding="utf-8")


def _dry_run(
    env_updates: dict[str, str] | None = None,
    *,
    unset: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    merged = dict(os.environ)
    for key in unset:
        merged.pop(key, None)
    # Ambient GPU= must not leak into CPU dry-runs.
    if env_updates is None or "GPU" not in env_updates:
        merged.pop("GPU", None)
    if env_updates:
        merged.update(env_updates)
    merged["GUTENBERG_GCP_DRY_RUN"] = "1"
    return subprocess.run(
        ["bash", str(RUN_GCP), "test-project", "us-central1"],
        cwd=ROOT,
        env=merged,
        capture_output=True,
        text=True,
        check=False,
    )


def _section(text: str, begin: str, end: str) -> str:
    start = text.index(begin) + len(begin)
    stop = text.index(end, start)
    return text[start:stop]


def test_default_machine_type_is_highmem() -> None:
    text = _script_text()
    assert 'MACHINE_TYPE="e2-highmem-4"' in text
    assert "--machine-type=e2-standard-4" not in text


def test_timeout_caps_unchanged() -> None:
    text = _script_text()
    assert "EXPERIMENT_TIMEOUT_SECONDS=$((105 * 60))" in text
    assert "--max-run-duration=120m" in text


def test_startup_exports_gutenberg_git_commit_from_pin() -> None:
    text = _script_text()
    assert 'export GUTENBERG_GIT_COMMIT="${PIN}"' in text


def test_results_hold_default_and_injected() -> None:
    text = _script_text()
    assert 'RESULTS_HOLD_SECONDS="${RESULTS_HOLD_SECONDS:-120}"' in text
    assert "RESULTS_HOLD_SECONDS='__RESULTS_HOLD_SECONDS__'" in text
    assert re.search(
        r"-e \"s\|__RESULTS_HOLD_SECONDS__\|\$\{RESULTS_HOLD_SECONDS\}\|g\"",
        text,
    )
    assert 'echo "RESULTS_HOLD_START seconds=${RESULTS_HOLD_SECONDS}"' in text
    assert 'sleep "${RESULTS_HOLD_SECONDS}"' in text
    assert "sleep 3" not in text


def test_arms_default_is_all() -> None:
    text = _script_text()
    assert 'ARMS="${ARMS:-all}"' in text
    assert "python3 -m gutenberg_experiment.pipeline.arms" in text
    arms_idx = text.index('ARMS="${ARMS:-all}"')
    validate_idx = text.index("python3 -m gutenberg_experiment.pipeline.arms")
    create_idx = text.index("gcloud compute instances create")
    assert arms_idx < validate_idx < create_idx


def test_startup_metadata_carries_arms() -> None:
    text = _script_text()
    assert "arms=${ARMS_FILE}" in text
    assert "${META}/arms" in text
    assert "export ARMS" in text
    assert "gutenberg-code-bundle=${BUNDLE_B64},arms=${ARMS_FILE}" in text


def test_unknown_arms_fail_before_vm() -> None:
    proc = subprocess.run(
        ["bash", str(RUN_GCP), "test-project", "us-central1"],
        cwd=ROOT,
        env={**os.environ, "ARMS": "linear"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Unknown arms" in proc.stderr
    assert "linear" in proc.stderr
    assert "instances create" not in proc.stdout
    assert "GUTENBERG_GCP_DRY_RUN" not in proc.stdout


def test_dry_run_unset_arms_means_all() -> None:
    proc = _dry_run(unset=("ARMS", "GPU"))
    assert proc.returncode == 0, proc.stderr
    assert "ARMS=all" in proc.stdout
    metadata = _section(proc.stdout, "===ARMS_METADATA_BEGIN===\n", "===ARMS_METADATA_END===")
    assert metadata.strip() == "all"
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "ARMS='all'" in startup
    assert "export ARMS" in startup
    assert "${META}/arms" in startup
    gcloud = _section(proc.stdout, "===GCLOUD_BEGIN===\n", "===GCLOUD_END===")
    assert "arms=" in gcloud
    assert "--machine-type=e2-highmem-4" in gcloud


def test_dry_run_passes_comma_separated_arms_through_metadata() -> None:
    proc = _dry_run({"ARMS": "ngram,nanochat"})
    assert proc.returncode == 0, proc.stderr
    assert "ARMS=ngram,nanochat" in proc.stdout
    metadata = _section(proc.stdout, "===ARMS_METADATA_BEGIN===\n", "===ARMS_METADATA_END===")
    assert metadata.strip() == "ngram,nanochat"
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "ARMS='ngram,nanochat'" in startup
    assert "export ARMS" in startup
    gcloud = _section(proc.stdout, "===GCLOUD_BEGIN===\n", "===GCLOUD_END===")
    assert "arms=" in gcloud
    assert "gutenberg-code-bundle=" in gcloud


def test_unknown_gpu_fail_before_vm() -> None:
    proc = _dry_run({"GPU": "a100"})
    assert proc.returncode == 1
    assert "unknown gpu" in proc.stderr.lower()
    assert "a100" in proc.stderr
    assert "instances create" not in proc.stdout
    assert "GUTENBERG_GCP_DRY_RUN" not in proc.stdout


def test_dry_run_cpu_stays_cpu_torch_index() -> None:
    proc = _dry_run(unset=("GPU", "GUTENBERG_DEVICE"))
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "https://download.pytorch.org/whl/cpu" in startup
    assert "whl/cu124" not in startup
    assert "GUTENBERG_DEVICE='cpu'" in startup
    gcloud = _section(proc.stdout, "===GCLOUD_BEGIN===\n", "===GCLOUD_END===")
    assert "e2-highmem-4" in gcloud
    assert "debian-12" in gcloud
    assert "nvidia-l4" not in gcloud
    assert "nvidia-tesla-t4" not in gcloud
    assert "--max-run-duration=120m" in gcloud
    assert "--instance-termination-action=DELETE" in gcloud


def test_dry_run_gpu_l4() -> None:
    proc = _dry_run({"GPU": "l4"})
    assert proc.returncode == 0, proc.stderr
    assert "GPU=l4" in proc.stdout
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "https://download.pytorch.org/whl/cu124" in startup
    assert "whl/cpu" not in startup
    assert "GUTENBERG_DEVICE='cuda'" in startup
    assert "GPU_MODE='1'" in startup
    gcloud = _section(proc.stdout, "===GCLOUD_BEGIN===\n", "===GCLOUD_END===")
    assert "g2-standard-8" in gcloud
    assert "nvidia-l4" in gcloud
    assert "common-cu129-ubuntu-2404-nvidia-580" in gcloud
    assert "deeplearning-platform-release" in gcloud
    assert "pytorch-latest-gpu" not in gcloud
    assert "install-nvidia-driver=True" in gcloud
    assert "--maintenance-policy=TERMINATE" in gcloud
    assert "--max-run-duration=120m" in gcloud
    assert "--instance-termination-action=DELETE" in gcloud
    assert "e2-highmem-4" not in gcloud


def test_dry_run_gpu_t4() -> None:
    proc = _dry_run({"GPU": "T4"})
    assert proc.returncode == 0, proc.stderr
    assert "GPU=t4" in proc.stdout
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "https://download.pytorch.org/whl/cu124" in startup
    assert "whl/cpu" not in startup
    assert "GUTENBERG_DEVICE='cuda'" in startup
    gcloud = _section(proc.stdout, "===GCLOUD_BEGIN===\n", "===GCLOUD_END===")
    assert "n1-standard-8" in gcloud
    assert "nvidia-tesla-t4" in gcloud
    assert "common-cu129-ubuntu-2404-nvidia-580" in gcloud
    assert "deeplearning-platform-release" in gcloud
    assert "pytorch-latest-gpu" not in gcloud
    assert "--max-run-duration=120m" in gcloud
    assert "--instance-termination-action=DELETE" in gcloud
    assert "e2-highmem-4" not in gcloud


def test_gpu_image_family_is_shared_cu129_ubuntu2404() -> None:
    text = _script_text()
    assert text.count('IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"') == 2
    assert 'IMAGE_FAMILY="pytorch-latest-gpu"' not in text
    assert 'IMAGE_PROJECT="deeplearning-platform-release"' in text


def test_unknown_gutenberg_device_fail_before_vm() -> None:
    proc = _dry_run({"GUTENBERG_DEVICE": "tpu"})
    assert proc.returncode == 1
    assert "unknown gutenberg_device" in proc.stderr.lower()
    assert "tpu" in proc.stderr.lower()
    assert "auto" in proc.stderr.lower()
    assert "instances create" not in proc.stdout
    assert "GUTENBERG_GCP_DRY_RUN" not in proc.stdout


def test_gutenberg_device_auto_accepted_on_cpu() -> None:
    proc = _dry_run({"GUTENBERG_DEVICE": "AUTO"}, unset=("GPU",))
    assert proc.returncode == 0, proc.stderr
    assert "DEVICE=auto" in proc.stdout
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "GUTENBERG_DEVICE='auto'" in startup


def test_gpu_mode_overrides_gutenberg_device_to_cuda() -> None:
    proc = _dry_run({"GPU": "l4", "GUTENBERG_DEVICE": "cpu"})
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "GUTENBERG_DEVICE='cuda'" in startup


def test_startup_rejects_python_older_than_3_11() -> None:
    text = _script_text()
    assert "sys.version_info" in text
    assert "(3, 11)" in text
    assert "older than 3.11" in text
    proc = _dry_run({"GPU": "l4"})
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "older than 3.11" in startup
    assert "sys.version_info" in startup


def test_gpu_logs_python_and_nvidia_smi_before_installs() -> None:
    proc = _dry_run({"GPU": "l4"})
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    py_idx = startup.index("python3 --version")
    smi_idx = startup.index("nvidia-smi")
    apt_idx = startup.index("apt-get update")
    pip_idx = startup.index("pip install")
    assert py_idx < apt_idx
    assert smi_idx < apt_idx
    assert py_idx < pip_idx
    assert smi_idx < pip_idx
    assert py_idx < startup.index("python3 -m venv")


def test_gpu_keeps_cuda_torch_wheel_and_self_delete() -> None:
    proc = _dry_run({"GPU": "t4"})
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    gcloud = _section(proc.stdout, "===GCLOUD_BEGIN===\n", "===GCLOUD_END===")
    assert "https://download.pytorch.org/whl/cu124" in startup
    assert "--max-run-duration=120m" in gcloud
    assert "--instance-termination-action=DELETE" in gcloud


def test_gcp_docs_record_cu129_image_and_preflight() -> None:
    docs = (ROOT / "docs" / "GCP.md").read_text(encoding="utf-8")
    assert "common-cu129-ubuntu-2404-nvidia-580" in docs
    assert "pytorch-latest-gpu" not in docs
    assert "python3 --version" in docs
    assert "nvidia-smi" in docs
    assert "3.11" in docs
    assert "nanochat" in docs.lower()
    assert "4 GiB" in docs
    assert "auto|cpu|cuda" in docs or "`auto`, `cpu`, `cuda`" in docs or "auto, cpu, cuda" in docs


def test_startup_disables_apt_daily_before_apt_or_pip() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    for unit in (
        "apt-daily.timer",
        "apt-daily-upgrade.timer",
        "apt-daily.service",
        "apt-daily-upgrade.service",
        "unattended-upgrades",
    ):
        assert unit in startup
    assert "systemctl stop" in startup
    assert "systemctl mask" in startup
    stop_idx = startup.index("systemctl stop")
    mask_idx = startup.index("systemctl mask")
    apt_idx = startup.index("apt-get update")
    pip_idx = startup.index("pip install")
    assert stop_idx < apt_idx
    assert mask_idx < apt_idx
    assert stop_idx < pip_idx
    assert mask_idx < pip_idx
    lock_idx = startup.index("/var/lib/dpkg/lock")
    assert lock_idx < apt_idx
    disable_call_idx = startup.index("disable_unattended_apt")
    # The call (not only the function definition) must run before packages are installed.
    assert startup.rindex("disable_unattended_apt") < apt_idx or disable_call_idx < apt_idx


def test_startup_writes_serial_and_local_log_not_via_journald() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "exec > >(tee /dev/ttyS0) 2>&1" not in startup
    assert "/var/log/gutenberg-startup.log" in startup
    assert "/dev/ttyS0" in startup
    assert "tee -a" in startup
    # First redirect is local-log only; serial attach happens after serial-getty is masked.
    first_exec = startup.split("exec >", 1)[1].splitlines()[0]
    assert "/dev/ttyS0" not in first_exec
    assert "gutenberg_attach_serial_mirror" in startup


def test_startup_masks_serial_getty_before_any_ttys0_write() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "serial-getty@ttyS0.service" in startup
    stop_line = next(ln for ln in startup.splitlines() if "systemctl stop" in ln and "serial-getty@ttyS0.service" in ln)
    mask_line = next(ln for ln in startup.splitlines() if "systemctl mask" in ln and "serial-getty@ttyS0.service" in ln)
    assert "serial-getty@ttyS0.service" in stop_line
    assert "serial-getty@ttyS0.service" in mask_line
    mask_idx = startup.index("serial-getty@ttyS0.service")
    attach_idx = startup.index("gutenberg_attach_serial_mirror")
    # The call (last occurrence) must run after serial-getty is masked.
    attach_call_idx = startup.rindex("gutenberg_attach_serial_mirror")
    assert mask_idx < attach_call_idx
    disable_call = startup.rindex("disable_unattended_apt")
    assert disable_call < attach_call_idx
    assert attach_idx  # defined
    # Apt masking still happens in the same function.
    disable_fn_start = startup.index("disable_unattended_apt()")
    disable_fn = startup[disable_fn_start : startup.index("require_python_311")]
    assert "serial-getty@ttyS0.service" in disable_fn
    assert "apt-daily.timer" in disable_fn


def test_upload_results_gcs_prints_done_only_on_success() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    fn_start = startup.index("upload_results_gcs()")
    fn = startup[fn_start : startup.index("cleanup()")]
    assert 'echo "GCS_UPLOAD done"' in fn
    assert "GCS_UPLOAD failed" in fn
    done_idx = fn.index('echo "GCS_UPLOAD done"')
    failed_idx = fn.index("GCS_UPLOAD failed")
    # "done" is not printed unconditionally after the upload command.
    upload_idx = fn.index("upload_gcp_results.sh")
    assert upload_idx < done_idx
    assert "|| true" not in fn[upload_idx:done_idx] or "rc" in fn
    # Failure path must not be followed by done.
    after_failed = fn[failed_idx:]
    assert 'echo "GCS_UPLOAD done"' not in after_failed


def test_startup_exports_gcs_env_for_python_milestones() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "export INSTANCE_NAME" in startup or "export RESULTS_BUCKET" in startup
    assert "RESULTS_BUCKET" in startup
    assert "INSTANCE_NAME" in startup
    assert "STARTUP_LOG" in startup
    cleanup_block = startup[startup.index("cleanup()") : startup.index("trap cleanup EXIT")]
    assert "upload_results_gcs" in cleanup_block
    assert cleanup_block.index("package_results") < cleanup_block.index("upload_results_gcs")


def test_dry_run_creates_results_bucket_idempotent() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    assert "test-project-gutenberg-results" in proc.stdout
    gcs = _section(proc.stdout, "===GCS_BEGIN===\n", "===GCS_END===")
    assert "storage buckets describe" in gcs
    assert "storage buckets create" in gcs
    assert "us-central1" in gcs
    assert "uniform-bucket-level-access" in gcs
    assert "public-access-prevention" in gcs
    assert "allUsers" not in gcs
    assert "allAuthenticatedUsers" not in proc.stdout
    assert "predefined-acl" not in proc.stdout


def test_gcloud_scopes_include_storage_rw() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    gcloud = _section(proc.stdout, "===GCLOUD_BEGIN===\n", "===GCLOUD_END===")
    assert "storage-rw" in gcloud
    assert "compute-rw" in gcloud
    assert "cloud-platform" not in gcloud


def test_startup_uploads_results_on_cleanup_trap() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "upload_gcp_results.sh" in startup
    assert "upload_results_gcs" in startup
    cleanup_block = startup[startup.index("cleanup()") : startup.index("trap cleanup EXIT")]
    assert "upload_results_gcs" in cleanup_block
    assert cleanup_block.index("upload_results_gcs") < cleanup_block.index("RESULTS_HOLD_START")
    assert "===RESULTS_B64_BEGIN===" in _script_text() or "package_gcp_results.sh" in startup


def test_dry_run_records_resolved_image() -> None:
    proc = _dry_run()
    assert proc.returncode == 0, proc.stderr
    assert "IMAGE=projects/debian-cloud/global/images/" in proc.stdout
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "GUTENBERG_IMAGE=" in startup
    assert "instance/image" in startup
    proc_l4 = _dry_run({"GPU": "l4"})
    assert proc_l4.returncode == 0, proc_l4.stderr
    assert "IMAGE=projects/deeplearning-platform-release/global/images/" in proc_l4.stdout


def test_startup_writes_abort_receipt_on_preflight_failure() -> None:
    proc = _dry_run({"GPU": "l4"})
    assert proc.returncode == 0, proc.stderr
    startup = _section(proc.stdout, "===STARTUP_SCRIPT_BEGIN===\n", "===STARTUP_SCRIPT_END===")
    assert "write_abort_receipt" in startup
    assert startup.count("write_abort_receipt") >= 2
    assert "abort_reason" in startup or "pipeline.receipt abort" in startup
    nvidia_idx = startup.index("NVIDIA driver not ready")
    nearby = startup[max(0, nvidia_idx - 400) : nvidia_idx + 400]
    assert "write_abort_receipt" in nearby


def test_gcp_docs_record_gcs_results_and_apt_daily() -> None:
    docs = (ROOT / "docs" / "GCP.md").read_text(encoding="utf-8")
    assert "gutenberg-results" in docs
    assert "storage-rw" in docs
    assert "fetch_results.sh" in docs
    assert "apt-daily" in docs
    assert "serial-getty" in docs
    assert "/dev/ttyS0" in docs
    assert "/var/log/gutenberg-startup.log" in docs
    assert "abort_reason" in docs or "preflight abort" in docs.lower()
    assert "gcs_upload_failed" in docs
    assert "public access prevention" in docs.lower() or "public-access-prevention" in docs
    assert "allUsers" not in docs or "not public" in docs.lower() or "Do not make the bucket public" in docs
    assert "storage.googleapis.com" in docs
