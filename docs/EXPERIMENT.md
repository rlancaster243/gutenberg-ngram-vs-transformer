# Gutenberg experiment v1

## One-command reproduction

```bash
./scripts/run_experiment.sh
```

Requires a frozen `data/corpus_manifest.json` in the repo (built via `python -m gutenberg_experiment.cli build-manifest`). The run:

1. Verifies manifest hashes against freshly downloaded or cached text.
2. Trains the subword tokenizer on **train** books only.
3. Trains the Transformer (~5.3M parameters (5,322,240); 60-minute wall-clock cap and 5,000,000-token training cap) and selects the checkpoint on **validation** loss.
4. Fits the smoothed n-gram on **train** and tunes order on **validation** only (runs **after** Transformer training — no Python thread overlap with PyTorch).
5. Scores both models on **test** books with identical next-token targets.
6. Writes `artifacts/run_receipt.json` (including per-stage peak RSS in `stage_peak_rss_mib`).

See [PASS_BAR.md](./PASS_BAR.md) for the pre-declared pass criteria and [AMENDMENTS.md](./AMENDMENTS.md) for owner-approved outcome and ops notes.

## Canary (wiring only)

```bash
python -m gutenberg_experiment.cli canary
```

Uses three tiny fixtures (`data/fixtures/canary/`, 2 train / 1 validation). No network.

## Book catalog integrity

`data/book_catalog.json` lists 30 primary-edition Gutenberg IDs (20 train / 5 validation / 5 test) with authors disjoint across splits. `data/fixtures/catalog_gutenberg_headers.json` pins each ID to Project Gutenberg **Title** / **Author** lines from downloaded plaintext headers. `validate_catalog()` checks split counts, author-disjoint splits, and those pinned headers (not just JSON strings).

## Runtime projection

`python -m gutenberg_experiment.pipeline.profile_run` extrapolates wall time on **e2-standard-4** (4 vCPU): Transformer time from a canary micro-benchmark (with parameter-count scaling), tokenizer/encode from measured full-corpus constants, and n-gram fit+tune plus test scoring from **measured full-corpus** timings on **e2-standard-2** (**not** scaled by vCPU — single-threaded Python). Stages are **sequential** (no overlap). The GCP launcher experiment timeout is **105 minutes** with a **120-minute** VM cap (`scripts/run_gcp.sh`). The VM shape **`e2-standard-4`** is an **ops** default in that script, not a PASS_BAR pre-registration; see [AMENDMENTS.md](./AMENDMENTS.md).