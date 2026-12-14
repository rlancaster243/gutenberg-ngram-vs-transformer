#!/usr/bin/env bash
# Shared GCP helpers sourced by run_gcp.sh and fetch_results.sh (operator machine).
# shellcheck shell=bash
# Functions are used by sourcers; standalone `bash -n` / shellcheck of this file
# should not treat them as unused.
# shellcheck disable=SC2317,SC2329

gutenberg_results_bucket() {
  local project="${1:?project id required}"
  printf '%s-gutenberg-results\n' "${project}"
}

gutenberg_results_prefix() {
  local project="${1:?project id required}"
  local instance="${2:?instance name required}"
  printf 'gs://%s/%s\n' "$(gutenberg_results_bucket "${project}")" "${instance}"
}

normalize_gce_image_selflink() {
  local link="${1:?image selfLink or name required}"
  if [[ "${link}" == *"/compute/v1/"* ]]; then
    printf '%s\n' "${link##*/compute/v1/}"
  else
    printf '%s\n' "${link}"
  fi
}

resolve_image_from_family() {
  local family="${1:?image family required}"
  local project="${2:?image project required}"
  local link
  link="$(gcloud compute images describe-from-family "${family}" \
    --project="${project}" \
    --format='value(selfLink)')"
  normalize_gce_image_selflink "${link}"
}

ensure_gutenberg_results_bucket() {
  local project="${1:?project id required}"
  local region="${2:?region required}"
  local uri
  uri="gs://$(gutenberg_results_bucket "${project}")"
  if gcloud storage buckets describe "${uri}" --project="${project}" >/dev/null 2>&1; then
    gcloud storage buckets update "${uri}" \
      --project="${project}" \
      --public-access-prevention
    printf '%s\n' "${uri}"
    return 0
  fi
  gcloud storage buckets create "${uri}" \
    --project="${project}" \
    --location="${region}" \
    --uniform-bucket-level-access \
    --public-access-prevention
  printf '%s\n' "${uri}"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "error: source scripts/gcp_helpers.sh; it is not a CLI" >&2
  exit 2
fi
