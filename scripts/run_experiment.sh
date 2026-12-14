#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${SEED:-42}"
ARMS="${ARMS:-all}"
MANIFEST="${MANIFEST:-data/corpus_manifest.json}"
EXPECTED_MANIFEST_SHA256="${EXPECTED_MANIFEST_SHA256:-}"
python -m pip install -q -e ".[dev]"
if [[ ! -f data/corpus_manifest.json ]]; then
  python -m gutenberg_experiment.cli build-manifest
fi
RUN_ARGS=(run --seed "$SEED" --manifest "$MANIFEST" --arms "$ARMS")
if [[ -n "${EXPECTED_MANIFEST_SHA256}" ]]; then
  RUN_ARGS+=(--expected-manifest-sha256 "$EXPECTED_MANIFEST_SHA256")
fi
if [[ -n "${GUTENBERG_DEVICE:-}" ]]; then
  RUN_ARGS+=(--device "$GUTENBERG_DEVICE")
fi
python -m gutenberg_experiment.cli "${RUN_ARGS[@]}"