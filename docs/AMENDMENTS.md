# v1 amendments (not edits to PASS_BAR.md)

PASS_BAR.md stays fixed. This file records owner-approved interpretations and code-level choices that depart from or extend what the pass bar text alone states.

## Training token floor when the 60-minute wall cap wins (owner)

If Transformer training stops on the **60-minute wall clock** before processing the full **5,000,000-token** training cap, a run is **not** classified as **Inconclusive** solely for that reason when at least **3.7M** training tokens were processed. Outcome logic lives in `gutenberg_experiment.eval.outcome` (`TRANSFORMER_MIN_TOKENS_WALL_CLOCK_OUTCOME`). PASS_BAR.md row for Inconclusive is unchanged; this amendment constrains how we apply it.

## Compute shape for GCP runs (ops, not preregistration)

Full experiments launched via `scripts/run_gcp.sh` use **`e2-standard-4`** (4 vCPU, 16 GB RAM) with `TORCH_NUM_THREADS=4` so the ~6.4 GB n-gram RSS peak and the **105-minute** launcher timeout have margin. PASS_BAR.md does not name a machine type; see [GCP.md](./GCP.md).

## Transformer batch size (code default)

Production training uses `batch_size=16` in `train_transformer` (not stated in PASS_BAR.md). Canary and profile micro-benches may use smaller batches for speed.