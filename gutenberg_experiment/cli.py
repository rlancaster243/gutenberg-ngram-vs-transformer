"""CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gutenberg_experiment.constants import CATALOG_PATH, MANIFEST_PATH
from gutenberg_experiment.data.manifest import build_manifest


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="gutenberg-exp")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_manifest = sub.add_parser("build-manifest", help="Download Gutenberg texts and write frozen manifest")
    p_manifest.add_argument("--rebuild", action="store_true")
    p_manifest.add_argument("--from-cache", action="store_true", help="Build from data/corpus_cached/*.txt (no network)")
    p_manifest.add_argument("--catalog", type=Path, default=CATALOG_PATH)

    p_run = sub.add_parser("run", help="Reproduce split comparison and write run receipt")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--rebuild-manifest", action="store_true")
    p_run.add_argument("--receipt", type=Path, default=None)
    p_run.add_argument("--manifest", type=Path, default=None, help="Frozen corpus manifest path")
    p_run.add_argument(
        "--expected-manifest-sha256",
        type=str,
        default=None,
        help="If set, verify --manifest (or default) matches this sha256",
    )
    p_run.add_argument(
        "--arms",
        type=str,
        default="all",
        help="Comma-separated arms: transformer,ngram,nanochat (or 'all')",
    )
    p_run.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda"),
        default=None,
        help=(
            "Compute device: cpu (default), cuda, or auto (cuda if available else cpu). "
            "Overrides env GUTENBERG_DEVICE. Default stays CPU even if CUDA is present."
        ),
    )
    p_run.add_argument(
        "--replicate",
        action="store_true",
        help="After a pass, run a second seed (documented v1 follow-up)",
    )

    p_canary = sub.add_parser("canary", help="Fixture canaries (transformer + nanochat wiring)")
    p_canary.add_argument("--seed", type=int, default=0)

    sub.add_parser(
        "profile",
        help="CPU stage timing on canary fixtures with extrapolation to full 30-book run",
    )

    args = parser.parse_args(argv)

    if args.cmd == "build-manifest":
        if MANIFEST_PATH.exists() and not args.rebuild:
            print(f"Manifest exists at {MANIFEST_PATH}; use --rebuild to replace.")
            return 0
        from gutenberg_experiment.constants import DATA_DIR
        from gutenberg_experiment.data.download import CORPUS_CACHE_DIR

        text_by_id = None
        use_network = True
        if args.from_cache:
            use_network = False
            text_by_id = {}
            for p in CORPUS_CACHE_DIR.glob("*.txt"):
                text_by_id[int(p.stem)] = p.read_text(encoding="utf-8")
            if not text_by_id:
                print(f"No cache files in {CORPUS_CACHE_DIR}", file=sys.stderr)
                return 1
        manifest = build_manifest(
            catalog_path=args.catalog,
            use_network=use_network,
            text_by_id=text_by_id,
        )
        print(f"Wrote manifest with {len(manifest.books)} books to {MANIFEST_PATH}")
        return 0

    if args.cmd == "canary":
        from gutenberg_experiment.pipeline.canary import run_canary, run_nanochat_canary

        report = run_canary(seed=args.seed)
        nc_report = run_nanochat_canary(seed=args.seed)
        merged = {**report.to_json(), "nanochat": nc_report.to_json()}
        print(json.dumps(merged, indent=2))
        return 0

    if args.cmd == "profile":
        from gutenberg_experiment.pipeline.profile_run import profile_pipeline

        report = profile_pipeline()
        print(json.dumps(report.to_json(), indent=2))
        return 0

    if args.cmd == "run":
        from gutenberg_experiment.pipeline.run import run_experiment

        manifest_path = args.manifest or MANIFEST_PATH
        seeds = [args.seed]
        if args.replicate:
            seeds.append(args.seed + 1)
        last_receipt = None
        for s in seeds:
            last_receipt = run_experiment(
                seed=s,
                rebuild_manifest=args.rebuild_manifest,
                manifest_path=manifest_path,
                expected_manifest_sha256=args.expected_manifest_sha256,
                arms=args.arms,
                device=args.device,
                use_network=True,
                receipt_path=args.receipt,
            )
            if not last_receipt.pass_bar.get("pass"):
                break
        print(json.dumps(last_receipt.__dict__, indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())