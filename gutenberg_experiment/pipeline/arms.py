"""Experiment arm selection. Stdlib-only so the GCP launcher can validate before a VM exists."""

from __future__ import annotations

import sys

VALID_ARMS = frozenset({"transformer", "ngram", "nanochat"})


def parse_arms(spec: str) -> set[str]:
    spec = spec.strip().lower()
    if spec == "all":
        return set(VALID_ARMS)
    arms = {part.strip() for part in spec.split(",") if part.strip()}
    unknown = arms - VALID_ARMS
    if unknown:
        raise ValueError(f"Unknown arms {unknown}; valid: {sorted(VALID_ARMS)}")
    if not arms:
        raise ValueError("At least one arm required")
    return arms


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print("usage: python -m gutenberg_experiment.pipeline.arms ARMS_SPEC", file=sys.stderr)
        return 2
    try:
        arms = parse_arms(argv[0])
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(",".join(sorted(arms)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
