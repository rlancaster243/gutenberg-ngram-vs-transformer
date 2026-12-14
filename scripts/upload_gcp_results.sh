#!/usr/bin/env bash
# Upload experiment artifacts to gs://BUCKET/INSTANCE/.
# Prefers gsutil; falls back to the GCS JSON API with a metadata-server token.
# Usage: upload_gcp_results.sh WORKDIR BUCKET INSTANCE [STARTUP_LOG]
# Do not make the bucket or objects public.
# Do not use set -e for the upload loop: one failed object must not skip the rest.
set -uo pipefail

WORKDIR="${1:?WORKDIR required}"
BUCKET="${2:?bucket name (no gs:// prefix) required}"
INSTANCE="${3:?instance name required}"
STARTUP_LOG="${4:-}"

failures=0

gcs_put() {
  local file="$1"
  local object_name="$2"
  [[ -f "${file}" ]] || return 0
  local dest="gs://${BUCKET}/${INSTANCE}/${object_name}"
  if command -v gsutil >/dev/null 2>&1; then
    if gsutil cp "${file}" "${dest}"; then
      echo "GCS_UPLOAD ${dest}"
      return 0
    fi
    echo "GCS_UPLOAD_FAIL ${dest}" >&2
    return 1
  fi
  local token
  token="$(curl -sf -H "Metadata-Flavor: Google" \
    http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
    | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")" || {
    echo "GCS_UPLOAD_FAIL ${dest} (no token)" >&2
    return 1
  }
  local encoded
  encoded="$(python3 -c "import urllib.parse, sys; print(urllib.parse.quote(sys.argv[1], safe=''))" \
    "${INSTANCE}/${object_name}")"
  if curl -sf -X POST \
    -H "Authorization: Bearer ${token}" \
    -H "Content-Type: application/octet-stream" \
    --data-binary "@${file}" \
    "https://storage.googleapis.com/upload/storage/v1/b/${BUCKET}/o?uploadType=media&name=${encoded}" \
    >/dev/null; then
    echo "GCS_UPLOAD ${dest}"
    return 0
  fi
  echo "GCS_UPLOAD_FAIL ${dest}" >&2
  return 1
}

try_put() {
  if ! gcs_put "$1" "$2"; then
    failures=$((failures + 1))
  fi
}

try_put "${WORKDIR}/artifacts/run_receipt.json" "run_receipt.json"
try_put "${WORKDIR}/data/corpus_manifest.json" "corpus_manifest.json"
try_put "${WORKDIR}/artifacts/tokenizer/tokenizer.json" "tokenizer.json"
if [[ -f /tmp/gutenberg-results.tar.gz ]]; then
  try_put /tmp/gutenberg-results.tar.gz "gutenberg-results.tar.gz"
fi
if [[ -n "${STARTUP_LOG}" ]]; then
  try_put "${STARTUP_LOG}" "gutenberg-startup.log"
fi
if [[ ! -f "${WORKDIR}/artifacts/run_receipt.json" && -f /var/lib/gutenberg/run_receipt.json ]]; then
  try_put /var/lib/gutenberg/run_receipt.json "run_receipt.json"
fi

echo "GCS_UPLOAD_FAILURES=${failures}"
if (( failures > 0 )); then
  exit 1
fi
