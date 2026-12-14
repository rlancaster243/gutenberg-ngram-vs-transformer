#!/usr/bin/env bash
# Download durable GCS results for a GCE instance launched by run_gcp.sh.
# Usage: PROJECT_ID=my-project ./scripts/fetch_results.sh INSTANCE [OUT_DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=gcp_helpers.sh
# shellcheck disable=SC1091
source "${ROOT}/scripts/gcp_helpers.sh"

INSTANCE="${1:?usage: fetch_results.sh INSTANCE [OUT_DIR]}"
OUT="${2:-./gcp-out/${INSTANCE}}"

if [[ -z "${PROJECT_ID:-}" ]]; then
  PROJECT_ID="$(gcloud config get-value project 2>/dev/null || true)"
fi
if [[ -z "${PROJECT_ID}" || "${PROJECT_ID}" == "(unset)" ]]; then
  echo "error: PROJECT_ID is required (export PROJECT_ID or configure gcloud)" >&2
  exit 1
fi

PREFIX="$(gutenberg_results_prefix "${PROJECT_ID}" "${INSTANCE}")"
mkdir -p "${OUT}"
echo "Fetching ${PREFIX}/ -> ${OUT}"
gsutil -m cp -r "${PREFIX}/*" "${OUT}/"
echo "Fetched results into ${OUT}:"
find "${OUT}" -type f | sort
