#!/usr/bin/env bash
# Launch a self-deleting GCE VM to run the full experiment.
# Default is CPU (e2-highmem-4, CPU torch wheel). Opt in with GPU=l4 or GPU=t4.
# Code is delivered via instance metadata (git archive); no git clone on the VM.
# Usage: ARMS=ngram,nanochat GPU=l4 ./scripts/run_gcp.sh PROJECT_ID REGION [SEED]
# ARMS is comma-separated: transformer, ngram, nanochat (or "all"). Default: all.
set -euo pipefail

PROJECT_ID="${1:?PROJECT_ID required}"
REGION="${2:?REGION required}"
SEED="${3:-42}"
ZONE="${REGION}-a"
INSTANCE="gutenberg-exp-$(date +%s)"
EXPERIMENT_TIMEOUT_SECONDS=$((105 * 60))  # 105m run; VM hard-capped at 120m by GCP
RESULTS_HOLD_SECONDS="${RESULTS_HOLD_SECONDS:-120}"  # serial capture window before self-delete
METADATA_VALUE_MAX_BYTES=262144         # 256 KiB GCE custom metadata value limit
ARMS="${ARMS:-all}"
DRY_RUN="${GUTENBERG_GCP_DRY_RUN:-0}"
GPU="${GPU:-}"
GPU="${GPU,,}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=gcp_helpers.sh
# shellcheck disable=SC1091
source "${ROOT}/scripts/gcp_helpers.sh"

RESULTS_BUCKET="$(gutenberg_results_bucket "${PROJECT_ID}")"

# CPU default: e2-highmem-4, Debian 12, CPU torch wheel.
MACHINE_TYPE="e2-highmem-4"
BOOT_DISK_SIZE="30GB"
IMAGE_FAMILY="debian-12"
IMAGE_PROJECT="debian-cloud"
ACCELERATOR_TYPE=""
TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
GUTENBERG_DEVICE="${GUTENBERG_DEVICE:-cpu}"
GUTENBERG_DEVICE="${GUTENBERG_DEVICE,,}"
case "${GUTENBERG_DEVICE}" in
  auto|cpu|cuda)
    ;;
  *)
    echo "error: unknown GUTENBERG_DEVICE=${GUTENBERG_DEVICE}; valid: auto, cpu, cuda" >&2
    exit 1
    ;;
esac
GPU_MODE="0"

case "${GPU}" in
  "")
    ;;
  l4)
    # g2-standard-8 + nvidia-l4-1
    MACHINE_TYPE="g2-standard-8"
    ACCELERATOR_TYPE="nvidia-l4"
    IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"
    IMAGE_PROJECT="deeplearning-platform-release"
    BOOT_DISK_SIZE="80GB"
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"
    GUTENBERG_DEVICE="cuda"
    GPU_MODE="1"
    ;;
  t4)
    # n1-standard-8 + nvidia-tesla-t4-1
    MACHINE_TYPE="n1-standard-8"
    ACCELERATOR_TYPE="nvidia-tesla-t4"
    IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"
    IMAGE_PROJECT="deeplearning-platform-release"
    BOOT_DISK_SIZE="80GB"
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"
    GUTENBERG_DEVICE="cuda"
    GPU_MODE="1"
    ;;
  *)
    echo "error: unknown GPU=${GPU}; valid: l4, t4 (unset or empty for CPU)" >&2
    exit 1
    ;;
esac

# Fail fast on unknown arms before gcloud / VM create (stdlib-only parser).
if ! python3 -m gutenberg_experiment.pipeline.arms "${ARMS}" >/dev/null; then
  exit 1
fi

if [[ "${DRY_RUN}" != "1" ]] && ! command -v gcloud >/dev/null 2>&1; then
  echo "gcloud CLI not found; install and authenticate before running." >&2
  exit 1
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "run_gcp.sh must be executed from a git checkout of this repository." >&2
  exit 1
fi

PIN="$(git rev-parse HEAD)"
if [[ "${DRY_RUN}" == "1" ]]; then
  RESOLVED_IMAGE="projects/${IMAGE_PROJECT}/global/images/${IMAGE_FAMILY}"
else
  RESOLVED_IMAGE="$(resolve_image_from_family "${IMAGE_FAMILY}" "${IMAGE_PROJECT}")"
fi
echo "PIN=${PIN}"
echo "ARMS=${ARMS}"
echo "GPU=${GPU:-cpu}"
echo "DEVICE=${GUTENBERG_DEVICE}"
echo "IMAGE=${RESOLVED_IMAGE}"
echo "RESULTS_BUCKET=gs://${RESULTS_BUCKET}"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "${TMPDIR}"' EXIT

ARMS_FILE="${TMPDIR}/arms.txt"
# Comma-separated ARMS cannot go in --metadata=k=v,k=v; use metadata-from-file.
printf '%s' "${ARMS}" >"${ARMS_FILE}"

BUNDLE_B64="${TMPDIR}/code-bundle.b64"
if [[ "${DRY_RUN}" == "1" ]]; then
  : >"${BUNDLE_B64}"
else
  git archive --format=tar.gz "${PIN}" | base64 -w0 >"${BUNDLE_B64}"
  BUNDLE_SIZE="$(wc -c <"${BUNDLE_B64}" | tr -d ' ')"
  if ((BUNDLE_SIZE > METADATA_VALUE_MAX_BYTES)); then
    echo "error: base64 code bundle is ${BUNDLE_SIZE} bytes; GCE metadata values must be <= ${METADATA_VALUE_MAX_BYTES} bytes (256 KiB)." >&2
    echo "Trim the repository or use a different delivery mechanism." >&2
    exit 1
  fi
fi

STARTUP="${TMPDIR}/startup.sh"
cat >"${STARTUP}" <<'STARTUP_HEAD'
#!/bin/bash
set -euo pipefail

STARTUP_LOG=/var/log/gutenberg-startup.log
mkdir -p /var/log /var/lib/gutenberg
touch "${STARTUP_LOG}" 2>/dev/null || STARTUP_LOG=/tmp/gutenberg-startup.log
# Local log is the full record. Do not attach /dev/ttyS0 until serial-getty is
# stopped and masked (serial-getty racing the port caused tee EIO and dropped
# RESULTS_B64). Discard tee's own stdout so journald restarts cannot SIGPIPE it.
exec > >(tee -a "${STARTUP_LOG}" >/dev/null) 2>&1

gutenberg_serial_write() {
  # Reopen the serial device for this line only. Hangup/EIO must not kill logging.
  local line="$1"
  local dev="${GUTENBERG_SERIAL_DEV:-/dev/ttyS0}"
  if [[ -e "${dev}" ]]; then
    printf '%s\n' "${line}" >"${dev}" 2>/dev/null || true
  fi
}

gutenberg_attach_serial_mirror() {
  local log="${1:-${STARTUP_LOG}}"
  exec > >(
    while IFS= read -r line || [[ -n "${line}" ]]; do
      printf '%s\n' "${line}" >>"${log}" || true
      gutenberg_serial_write "${line}"
    done
  ) 2>&1
}

INSTANCE_NAME='__INSTANCE__'
ZONE='__ZONE__'
PROJECT_ID='__PROJECT__'
SEED='__SEED__'
PIN='__PIN__'
ARMS='__ARMS__'
EXPERIMENT_TIMEOUT='__EXPERIMENT_TIMEOUT__'
RESULTS_HOLD_SECONDS='__RESULTS_HOLD_SECONDS__'
GPU_MODE='__GPU_MODE__'
GUTENBERG_DEVICE='__GUTENBERG_DEVICE__'
TORCH_INDEX_URL='__TORCH_INDEX_URL__'
RESULTS_BUCKET='__RESULTS_BUCKET__'
GUTENBERG_IMAGE='__IMAGE__'
WORKDIR=/opt/gutenberg-model
export WORKDIR
export INSTANCE_NAME
export RESULTS_BUCKET
export STARTUP_LOG
META=http://metadata.google.internal/computeMetadata/v1/instance/attributes
ARMS_META="$(curl -sf -H "Metadata-Flavor: Google" "${META}/arms" || true)"
if [[ -n "${ARMS_META}" ]]; then
  ARMS="${ARMS_META}"
fi
export ARMS
export GUTENBERG_DEVICE
export PIN
export SEED
export GUTENBERG_GIT_COMMIT="${PIN}"
IMAGE_META="$(curl -sf -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/image || true)"
if [[ -n "${IMAGE_META}" ]]; then
  GUTENBERG_IMAGE="${IMAGE_META}"
fi
export GUTENBERG_IMAGE

package_results() {
  if [[ -d "${WORKDIR}" ]]; then
    bash "${WORKDIR}/scripts/package_gcp_results.sh" "${WORKDIR}" || true
  fi
}

write_abort_receipt() {
  local reason="$1"
  mkdir -p /var/lib/gutenberg
  local dest="/var/lib/gutenberg/run_receipt.json"
  if [[ -d "${WORKDIR}/gutenberg_experiment" ]]; then
    mkdir -p "${WORKDIR}/artifacts"
    dest="${WORKDIR}/artifacts/run_receipt.json"
    if PYTHONPATH="${WORKDIR}${PYTHONPATH:+:${PYTHONPATH}}" \
         python3 -m gutenberg_experiment.pipeline.receipt abort \
           --reason "${reason}" --path "${dest}"; then
      cp -f "${dest}" /var/lib/gutenberg/run_receipt.json 2>/dev/null || true
      echo "ABORT_RECEIPT path=${dest} reason=${reason}"
      return 0
    fi
  fi
  python3 - "$dest" "$reason" <<'PY' || true
import json, os, platform, sys
from pathlib import Path
dest, reason = sys.argv[1], sys.argv[2]
p = Path(dest)
p.parent.mkdir(parents=True, exist_ok=True)
data = {
  "abort_reason": reason,
  "arms": [],
  "corpus_manifest_sha256": "",
  "device": os.environ.get("GUTENBERG_DEVICE") or None,
  "git_commit": os.environ.get("GUTENBERG_GIT_COMMIT") or os.environ.get("PIN") or "unknown",
  "hardware": "",
  "image": os.environ.get("GUTENBERG_IMAGE") or None,
  "mode": "full",
  "nanochat_compute_dtype": None,
  "pass_bar": {},
  "per_book": [],
  "python_version": platform.python_version(),
  "runtime_seconds": 0.0,
  "seed": int(os.environ.get("SEED", "42")),
  "stage": "preflight",
  "status": "aborted",
  "tokenizer_sha256": "",
  "tokens_processed": 0,
  "torch_compile": None,
  "torch_cuda_version": None,
  "torch_version": None,
}
try:
    import torch
    data["torch_version"] = torch.__version__
    data["torch_cuda_version"] = getattr(torch.version, "cuda", None)
except Exception:
    pass
p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("ABORT_RECEIPT path=%s reason=%s" % (p, reason), flush=True)
PY
}

upload_results_gcs() {
  echo "GCS_UPLOAD begin gs://${RESULTS_BUCKET}/${INSTANCE_NAME}/"
  local rc=0
  if [[ -f "${WORKDIR}/scripts/upload_gcp_results.sh" ]]; then
    bash "${WORKDIR}/scripts/upload_gcp_results.sh" \
      "${WORKDIR}" "${RESULTS_BUCKET}" "${INSTANCE_NAME}" "${STARTUP_LOG}" || rc=$?
  else
    if command -v gsutil >/dev/null 2>&1; then
      if [[ -f "${STARTUP_LOG}" ]]; then
        gsutil cp "${STARTUP_LOG}" \
          "gs://${RESULTS_BUCKET}/${INSTANCE_NAME}/gutenberg-startup.log" || rc=1
      fi
      if [[ -f /var/lib/gutenberg/run_receipt.json ]]; then
        gsutil cp /var/lib/gutenberg/run_receipt.json \
          "gs://${RESULTS_BUCKET}/${INSTANCE_NAME}/run_receipt.json" || rc=1
      fi
    fi
  fi
  if (( rc == 0 )); then
    echo "GCS_UPLOAD done"
  else
    echo "GCS_UPLOAD failed rc=${rc}"
  fi
  return "${rc}"
}

cleanup() {
  package_results || true
  upload_results_gcs || true
  echo "RESULTS_HOLD_START seconds=${RESULTS_HOLD_SECONDS}"
  sleep "${RESULTS_HOLD_SECONDS}"
  TOKEN="$(curl -sf -H "Metadata-Flavor: Google" \
    http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
    | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")" || return 0
  curl -sf -X DELETE \
    -H "Authorization: Bearer ${TOKEN}" \
    "https://compute.googleapis.com/compute/v1/projects/${PROJECT_ID}/zones/${ZONE}/instances/${INSTANCE_NAME}" \
    || true
}
trap cleanup EXIT

# apt lock-wait lines go to the local log (stdout) and to serial, but serial is
# only written after serial-getty is stopped+masked. Lines logged earlier are
# queued and replayed by apt_serial_ready.
APT_SERIAL_READY=0
APT_SERIAL_BACKLOG=()
apt_log() {
  local line="$1"
  echo "${line}"
  if (( APT_SERIAL_READY == 1 )); then
    gutenberg_serial_write "${line}"
  else
    APT_SERIAL_BACKLOG+=("${line}")
  fi
}

apt_serial_ready() {
  local line
  APT_SERIAL_READY=1
  for line in ${APT_SERIAL_BACKLOG[@]+"${APT_SERIAL_BACKLOG[@]}"}; do
    gutenberg_serial_write "${line}"
  done
  APT_SERIAL_BACKLOG=()
}

wait_for_apt_locks() {
  apt_log "APT_LOCK wait begin"
  local i=0
  local max=60
  while (( i < max )); do
    local busy=0
    if pgrep -x apt-get >/dev/null 2>&1 \
      || pgrep -x apt >/dev/null 2>&1 \
      || pgrep -x dpkg >/dev/null 2>&1 \
      || pgrep -x unattended-upgr >/dev/null 2>&1; then
      busy=1
    fi
    if command -v fuser >/dev/null 2>&1; then
      if fuser /var/lib/dpkg/lock >/dev/null 2>&1 \
        || fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1 \
        || fuser /var/lib/apt/lists/lock >/dev/null 2>&1 \
        || fuser /var/cache/apt/archives/lock >/dev/null 2>&1; then
        busy=1
      fi
    fi
    if (( busy == 0 )); then
      apt_log "APT_LOCK wait ok"
      return 0
    fi
    i=$((i + 1))
    apt_log "APT_LOCK wait i=${i}"
    sleep 2
  done
  apt_log "error: apt/dpkg lock still held"
  return 1
}

disable_unattended_apt() {
  apt_log "APT_DAILY_DISABLE begin"
  systemctl stop serial-getty@ttyS0.service apt-daily.timer apt-daily-upgrade.timer apt-daily.service apt-daily-upgrade.service unattended-upgrades || true
  systemctl mask serial-getty@ttyS0.service apt-daily.timer apt-daily-upgrade.timer apt-daily.service apt-daily-upgrade.service unattended-upgrades || true
  apt_serial_ready  # serial-getty is stopped and masked: safe to write ttyS0
  if ! wait_for_apt_locks; then
    write_abort_receipt "apt/dpkg lock still held"
    exit 1
  fi
  apt_log "APT_DAILY_DISABLE ok"
}

require_python_311() {
  python3 -c 'import sys
v = sys.version_info
if v < (3, 11):
    raise SystemExit(
        "error: python3 %d.%d.%d is older than 3.11 (required by pyproject.toml)"
        % (v.major, v.minor, v.micro)
    )
print("PYTHON_VERSION=%d.%d.%d" % (v.major, v.minor, v.micro), flush=True)
'
}

disable_unattended_apt
gutenberg_attach_serial_mirror "${STARTUP_LOG}"

echo "PIN=${PIN}"
echo "ARMS=${ARMS}"
echo "GPU_MODE=${GPU_MODE}"
echo "GUTENBERG_DEVICE=${GUTENBERG_DEVICE}"
echo "IMAGE=${GUTENBERG_IMAGE}"
echo "RESULTS_BUCKET=gs://${RESULTS_BUCKET}"

if [[ "${GPU_MODE}" == "1" ]]; then
  echo "GPU_PREINSTALL python3 --version"
  python3 --version
  echo "GPU_PREINSTALL nvidia-smi"
  nvidia-smi || echo "nvidia-smi not ready yet"
  if ! require_python_311; then
    write_abort_receipt "python3 older than 3.11"
    exit 1
  fi
fi

apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip curl ca-certificates

if [[ "${GPU_MODE}" != "1" ]]; then
  if ! require_python_311; then
    write_abort_receipt "python3 older than 3.11"
    exit 1
  fi
fi

mkdir -p "${WORKDIR}"
curl -sf -H "Metadata-Flavor: Google" "${META}/gutenberg-code-bundle" \
  | base64 -d | tar -xzf - -C "${WORKDIR}"
cd "${WORKDIR}"

PYTHONPATH="${WORKDIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 -m gutenberg_experiment.pipeline.python_version

python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url "${TORCH_INDEX_URL}"
pip install -q -e ".[dev]"

if [[ "${GPU_MODE}" == "1" ]]; then
  echo "GPU_DRIVER_WAIT begin"
  nvidia_ok=0
  i=0
  while [[ "${i}" -lt 36 ]]; do
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi; then
      nvidia_ok=1
      break
    fi
    if [[ -x /opt/deeplearning/install-driver.sh ]]; then
      /opt/deeplearning/install-driver.sh || true
    fi
    i=$((i + 1))
    sleep 5
  done
  if [[ "${nvidia_ok}" != "1" ]]; then
    echo "error: NVIDIA driver not ready (nvidia-smi failed)" >&2
    write_abort_receipt "NVIDIA driver not ready (nvidia-smi failed)"
    exit 1
  fi
  echo "GPU_DRIVER_WAIT ok"
fi

export SEED="${SEED}"
export ARMS="${ARMS}"
export GUTENBERG_DEVICE="${GUTENBERG_DEVICE}"
export GUTENBERG_GIT_COMMIT="${PIN}"
export GUTENBERG_IMAGE="${GUTENBERG_IMAGE}"
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-4}"

set +e
timeout --signal=TERM --kill-after=120 "${EXPERIMENT_TIMEOUT}" bash scripts/run_experiment.sh
EXP_EXIT=$?
set -e
echo "EXPERIMENT_EXIT=${EXP_EXIT}"

exit "${EXP_EXIT}"
STARTUP_HEAD

# Inject operator-known values into the startup script.
sed -i \
  -e "s|__INSTANCE__|${INSTANCE}|g" \
  -e "s|__ZONE__|${ZONE}|g" \
  -e "s|__PROJECT__|${PROJECT_ID}|g" \
  -e "s|__SEED__|${SEED}|g" \
  -e "s|__PIN__|${PIN}|g" \
  -e "s|__ARMS__|${ARMS}|g" \
  -e "s|__EXPERIMENT_TIMEOUT__|${EXPERIMENT_TIMEOUT_SECONDS}|g" \
  -e "s|__RESULTS_HOLD_SECONDS__|${RESULTS_HOLD_SECONDS}|g" \
  -e "s|__GPU_MODE__|${GPU_MODE}|g" \
  -e "s|__GUTENBERG_DEVICE__|${GUTENBERG_DEVICE}|g" \
  -e "s|__TORCH_INDEX_URL__|${TORCH_INDEX_URL}|g" \
  -e "s|__RESULTS_BUCKET__|${RESULTS_BUCKET}|g" \
  -e "s|__IMAGE__|${RESOLVED_IMAGE}|g" \
  "${STARTUP}"

METADATA="pin=${PIN}"
if [[ "${GPU_MODE}" == "1" ]]; then
  METADATA="pin=${PIN},install-nvidia-driver=True"
fi

GCLOUD_CREATE=(
  gcloud compute instances create "${INSTANCE}"
  --project="${PROJECT_ID}"
  --zone="${ZONE}"
  --machine-type="${MACHINE_TYPE}"
  --boot-disk-size="${BOOT_DISK_SIZE}"
  --image-family="${IMAGE_FAMILY}"
  --image-project="${IMAGE_PROJECT}"
  --scopes='compute-rw,storage-rw'
  --max-run-duration=120m
  --instance-termination-action=DELETE
  --metadata="${METADATA}"
  --metadata-from-file="startup-script=${STARTUP},gutenberg-code-bundle=${BUNDLE_B64},arms=${ARMS_FILE}"
  --provisioning-model=STANDARD
)
if [[ -n "${ACCELERATOR_TYPE}" ]]; then
  GCLOUD_CREATE+=(--accelerator="type=${ACCELERATOR_TYPE},count=1")
  GCLOUD_CREATE+=(--maintenance-policy=TERMINATE)
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "GUTENBERG_GCP_DRY_RUN=1"
  echo "===ARMS_METADATA_BEGIN==="
  cat "${ARMS_FILE}"
  echo
  echo "===ARMS_METADATA_END==="
  echo "===GCS_BEGIN==="
  echo "gcloud storage buckets describe gs://${RESULTS_BUCKET} --project=${PROJECT_ID}"
  echo "gcloud storage buckets create gs://${RESULTS_BUCKET} --project=${PROJECT_ID} --location=${REGION} --uniform-bucket-level-access --public-access-prevention"
  echo "gcloud storage buckets update gs://${RESULTS_BUCKET} --project=${PROJECT_ID} --public-access-prevention"
  echo "===GCS_END==="
  echo "===STARTUP_SCRIPT_BEGIN==="
  cat "${STARTUP}"
  echo "===STARTUP_SCRIPT_END==="
  echo "===GCLOUD_BEGIN==="
  printf '%q ' "${GCLOUD_CREATE[@]}"
  echo
  echo "===GCLOUD_END==="
  exit 0
fi

ensure_gutenberg_results_bucket "${PROJECT_ID}" "${REGION}" >/dev/null
"${GCLOUD_CREATE[@]}"

echo "Instance ${INSTANCE} created in ${ZONE}. Tailing serial output (Ctrl+C stops tail only):"
echo "Save serial output to a file and run: ./scripts/extract_gcp_results.sh <log> <out-dir>"
echo "Durable copy: PROJECT_ID=${PROJECT_ID} ./scripts/fetch_results.sh ${INSTANCE}"
gcloud compute instances tail-serial-port-output "${INSTANCE}" --zone="${ZONE}" --project="${PROJECT_ID}" || true
