#!/usr/bin/env bash
# Emit a base64 tar.gz (RESULTS_B64 block) for whatever experiment artifacts exist.
# Usage: ./scripts/package_gcp_results.sh WORKDIR
set -euo pipefail

WORKDIR="${1:?WORKDIR required}"
MANIFEST="${WORKDIR}/data/corpus_manifest.json"
RECEIPT="${WORKDIR}/artifacts/run_receipt.json"
TOK="${WORKDIR}/artifacts/tokenizer/tokenizer.json"

if [[ -f "${MANIFEST}" ]]; then
  echo "SHA256 corpus_manifest.json $(sha256sum "${MANIFEST}" | awk '{print $1}')"
else
  echo "SHA256 corpus_manifest.json MISSING"
fi
if [[ -f "${TOK}" ]]; then
  echo "SHA256 tokenizer.json $(sha256sum "${TOK}" | awk '{print $1}')"
else
  echo "SHA256 tokenizer.json MISSING"
fi

TAR_PATHS=()
[[ -f "${MANIFEST}" ]] && TAR_PATHS+=("data/corpus_manifest.json")
[[ -f "${RECEIPT}" ]] && TAR_PATHS+=("artifacts/run_receipt.json")

echo "===RESULTS_B64_BEGIN==="
if ((${#TAR_PATHS[@]} > 0)); then
  RESULTS_TAR="/tmp/gutenberg-results.tar.gz"
  tar -czf "${RESULTS_TAR}" -C "${WORKDIR}" "${TAR_PATHS[@]}"
  base64 -w0 <"${RESULTS_TAR}"
  echo
else
  echo
fi
echo "===RESULTS_B64_END==="