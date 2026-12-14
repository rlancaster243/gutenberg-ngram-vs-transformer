#!/usr/bin/env bash
# Extract experiment artifacts embedded in GCE serial port output.
# Usage: ./scripts/extract_gcp_results.sh SERIAL_LOG_FILE OUTPUT_DIR
set -euo pipefail

LOG="${1:?serial log file required}"
OUT="${2:?output directory required}"

if [[ ! -f "${LOG}" ]]; then
  echo "error: log file not found: ${LOG}" >&2
  exit 1
fi

BEGIN_MARK='===RESULTS_B64_BEGIN==='
END_MARK='===RESULTS_B64_END==='

B64="$(
  awk -v begin="${BEGIN_MARK}" -v end="${END_MARK}" '
    {
      line = $0
      gsub(/\r/, "", line)
    }
    seen_end { next }
    line == begin { flag = 1; next }
    line == end { flag = 0; seen_end = 1; next }
    flag
  ' "${LOG}" | tr -d '\n\r[:space:]'
)"

if [[ -z "${B64}" ]]; then
  echo "error: no base64 payload found between ${BEGIN_MARK} and ${END_MARK}" >&2
  exit 1
fi

mkdir -p "${OUT}"
TMP="$(mktemp)"
trap 'rm -f "${TMP}"' EXIT

if ! printf '%s' "${B64}" | base64 -d >"${TMP}" 2>/dev/null; then
  echo "error: failed to decode base64 results payload" >&2
  exit 1
fi

tar -xzf "${TMP}" -C "${OUT}"
echo "Extracted results into ${OUT}:"
find "${OUT}" -type f | sort