# Running the full experiment on Google Cloud (CPU default, optional GPU)

## Choice: Compute Engine VM

We use a **short-lived Compute Engine VM** rather than Cloud Run Jobs because:

- The workload is **long-running training** (up to about 105 minutes on-VM) plus data download and n-gram fitting.
- A single VM can run `scripts/run_experiment.sh` with a normal Python environment. **CPU is the default** (`e2-highmem-4`, no GPU). Opt-in GPU shapes are documented below.
- The VM can **delete itself** on completion via `gcloud compute instances delete`, and GCP also deletes the VM after **120 minutes** even if self-delete fails (`--max-run-duration=120m --instance-termination-action=DELETE` on every shape).

Cloud Run is better for short HTTP/request jobs; this experiment is closer to a batch training job on one machine.

## Operator prerequisites

- `gcloud` CLI authenticated (`gcloud auth login` — credentials stay on the operator machine, never in this repo).
- A GCP project with Compute Engine and Cloud Storage available (operator responsibility). The experiment calls no third-party API services, and the VM deletes itself after the run.
- A **local git checkout** of this repository at the commit you want to run (the launcher packs `git rev-parse HEAD` — no GitHub access on the VM).

## Usage

```bash
./scripts/run_gcp.sh <PROJECT_ID> <REGION> [SEED]
ARMS=ngram,nanochat ./scripts/run_gcp.sh <PROJECT_ID> <REGION> [SEED]
GPU=l4 ./scripts/run_gcp.sh <PROJECT_ID> <REGION> [SEED]
GPU=t4 ARMS=nanochat ./scripts/run_gcp.sh <PROJECT_ID> <REGION> [SEED]
```

Arguments:

| Argument | Meaning |
|----------|---------|
| `PROJECT_ID` | GCP project (not hard-coded in repo) |
| `REGION` | e.g. `us-central1` |
| `SEED` | optional random seed (default `42`) |

Environment:

| Variable | Meaning |
|----------|---------|
| `ARMS` | Comma-separated arms (`transformer`, `ngram`, `nanochat`) or `all`. Default when unset is **`all`** (v1 Transformer + n-gram + exploratory nanochat). Unknown values fail **before** any VM is created. Passed through instance metadata (`arms`) so `scripts/run_experiment.sh` on the VM runs only those arms. |
| `GPU` | Opt-in accelerator. Unset/empty = **CPU** (`e2-highmem-4`). `l4` = `g2-standard-8` + `nvidia-l4` count 1. `t4` = `n1-standard-8` + `nvidia-tesla-t4` count 1. Unknown values fail **before** any VM is created. |
| `GUTENBERG_DEVICE` | `cpu` (default), `cuda`, or `auto` (cuda if `torch.cuda.is_available()` else cpu). Values are lowercased. Unknown values fail **before** any VM is created (`auto`, `cpu`, `cuda` only). GPU mode then forces `cuda`. Same values are accepted as `gutenberg-exp run --device`. |
| `PROJECT_ID` (for `fetch_results.sh`) | GCP project used to name `gs://${PROJECT_ID}-gutenberg-results`. Required as env (or `gcloud config get-value project`) when downloading results. |

## GPU mode

CPU remains the default. Set `GPU=l4` or `GPU=t4` to create a GPU VM:

| `GPU` | Machine type | Accelerator | Image |
|-------|--------------|-------------|-------|
| unset | `e2-highmem-4` | none | Debian 12 (`debian-cloud`) |
| `l4` | `g2-standard-8` | `nvidia-l4` × 1 | Deep Learning VM `common-cu129-ubuntu-2404-nvidia-580` (`deeplearning-platform-release`) |
| `t4` | `n1-standard-8` | `nvidia-tesla-t4` × 1 | Deep Learning VM `common-cu129-ubuntu-2404-nvidia-580` (`deeplearning-platform-release`) |

GPU VMs add `--maintenance-policy=TERMINATE` (required for attached GPUs) and metadata `install-nvidia-driver=True`. `--max-run-duration=120m` and `--instance-termination-action=DELETE` are unchanged. The Deep Learning VM image is Ubuntu 24.04 (Python 3.12, which meets `requires-python = ">=3.11"`). Startup **fails fast** with a clear error if `python3` is older than 3.11.

Startup installs a **CUDA** PyTorch wheel from `https://download.pytorch.org/whl/cu124` (not the CPU index). CPU VMs still install from `https://download.pytorch.org/whl/cpu`. The VM exports `GUTENBERG_DEVICE=cuda` so training uses the GPU.

In GPU mode, startup logs `python3 --version` and `nvidia-smi` **before installing anything** (`apt-get` / `pip`). The later `nvidia-smi` wait loop (and `/opt/deeplearning/install-driver.sh` when present) still runs after installs.

### Quota

GPU mode needs **GPU quota in the chosen region** (zone `${REGION}-a`) **before** you launch:

| `GPU` | Typical quota names to raise |
|-------|------------------------------|
| `l4` | NVIDIA L4 GPUs (`nvidia-l4`), plus G2 CPU / N2-equivalent quota for `g2-standard-8` |
| `t4` | NVIDIA T4 GPUs (`nvidia-tesla-t4` / NVIDIA_TESLA_T4), plus N1 CPU quota for `n1-standard-8` |

The default CPU path needs **no GPU quota**. Request GPUs under IAM & Admin → Quotas (or the Compute Engine GPU quota page) for the project and region; without quota, `instances create` fails with a quota error.

### CUDA preflight (before training)

When the resolved device is CUDA (GPU mode), the experiment **scores test book 514** (Little Women — longest v1 test book) with the shared `score_shifted_ce_chunked` (`gutenberg_experiment/eval/score.py`) on an untrained production-size **Transformer and nanochat GPT** **before** training starts. It logs `torch.cuda.max_memory_allocated` per arm as `CUDA_PREFLIGHT arm=transformer|nanochat gutenberg_id=514 max_memory_allocated=…` and **exits non-zero** if **either** arm's peak allocation is **above 4 GiB**. This is a memory bound for chunked test scoring, not a training-quality check.

The completed `artifacts/run_receipt.json` records the effective `device`, nanochat compute dtype (`bf16` / `fp16` / `fp32`), whether `torch.compile` was used, `torch_version`, `torch_cuda_version` (`torch.version.cuda`), `python_version`, and the resolved GCE `image` (from `gcloud compute images describe-from-family` at launch, overwritten on the VM from the metadata server `instance/image` when present).

A **CUDA preflight abort** (peak allocation above 4 GiB, missing test book 514, NVIDIA driver not ready, Python older than 3.11, stuck apt/dpkg lock) still writes that receipt with those runtime fields filled from whatever the process can observe, plus `status=aborted`, `stage=preflight`, and `abort_reason`. A failed post-preflight GCS upload is the same shape with `abort_reason=gcs_upload_failed` and does not start training. The VM trap uploads that receipt to Cloud Storage even when the experiment never starts.

The VM also waits for `nvidia-smi` (and runs `/opt/deeplearning/install-driver.sh` when present) before `scripts/run_experiment.sh`.

The script:

1. Archives the **current commit** (`git archive` → gzip → base64) and attaches it as instance metadata (`gutenberg-code-bundle`). If the bundle exceeds the **256 KiB** metadata value limit, the script fails before creating the VM.
2. Creates an idempotent results bucket `gs://${PROJECT_ID}-gutenberg-results` in the run **region** (`gcloud storage buckets describe`, then `create` with `--uniform-bucket-level-access --public-access-prevention` if missing; existing buckets get `--public-access-prevention` via `gcloud storage buckets update`). **Do not make the bucket public.** Uniform bucket-level access is kept. The VM is given **`compute-rw,storage-rw`** scopes (still not `cloud-platform`).
3. Creates the VM: **Debian 12** `e2-highmem-4` by default (4 vCPU, 32 GB RAM, **no GPU**, 30 GB boot disk), or a Deep Learning VM GPU shape when `GPU=l4` / `GPU=t4`. Startup unpacks the archive from the metadata server — **no `git clone`**, no GitHub credentials. Resolves the image family to a concrete image name at launch and records it on the receipt.
4. Logs `PIN=<sha>` for the pinned commit and exports `GUTENBERG_GIT_COMMIT` from `PIN` so run receipts record the SHA without `.git` on the VM.
5. Enforces a **120-minute** VM lifetime with `--max-run-duration=120m --instance-termination-action=DELETE`, runs the experiment under **`timeout` 105 minutes** (with a **120-second** `kill-after` on SIGTERM), and keeps an exit **self-delete** trap on every path (success, failure, timeout, SIGTERM, preflight abort). After `===RESULTS_B64_END===`, the trap prints `RESULTS_HOLD_START seconds=<n>` and waits **`RESULTS_HOLD_SECONDS`** (default **120**, overridable on the launcher host) so slow serial-port polling can still capture the base64 block before the VM deletes itself. Artifacts are uploaded to `gs://${PROJECT_ID}-gutenberg-results/<instance>/` at **milestones**: right after CUDA preflight (or immediately before training when CUDA preflight is skipped), after each arm finishes (`transformer_train`, `ngram_fit`, `nanochat_train`), and again from the EXIT trap. The **post-preflight** upload is a **hard gate**: if it fails, the VM writes an abort receipt with `abort_reason=gcs_upload_failed`, skips training, and still emits `RESULTS_B64` on serial via the trap. The upload loop tries every object, prints `GCS_UPLOAD_FAILURES=<n>`, and never prints `GCS_UPLOAD done` after a failure. The **Python-side milestone uploads** and the hard-gate read-back have a timeout of **`GUTENBERG_GCS_TIMEOUT_SECONDS`** (default **300**; fractional values round up, invalid, non-finite or non-positive values fall back to 300). The timeout applies **per call**: the upload script and the hard-gate read-back each get their own, so the hard gate can wait up to twice the timeout. It is read from the process environment; the launcher does not set it, so the VM uses 300 unless it is exported. The whole process group (including a hung `gsutil`) is SIGKILLed on timeout, or when the Python process receives SIGTERM/an interrupt and its handler runs (if Python is SIGKILLed outright after `--kill-after`, a child may survive; the VM self-deletes anyway). A timed-out upload counts as failed (`GCS_UPLOAD milestone=<m> failed timeout=<n>s`). The **EXIT-trap upload in `run_gcp.sh` is not covered** by this timeout. At the **hard gate only**, after the upload script returns 0 the VM reads `gs://<bucket>/<instance>/run_receipt.json` back (`gsutil stat` when `gsutil` exists, otherwise `curl` with the metadata token against the GCS JSON API, since the Debian image may lack `gsutil`); a failed or timed-out read-back is `gcs_upload_failed` (`GCS_UPLOAD milestone=<m> readback ok|failed`), because the upload script silently skips missing local files. Later (per-arm) milestones are **warn only**: they log a failure and never read back or abort. The exit trap logs `GCS_UPLOAD failed rc=<n>`, where `<n>` is the upload script's exit status, not a failure count. The `APT_DAILY_DISABLE` / `APT_LOCK` lines (including the lock-timeout error) are written to the local log and to serial; lines logged before `serial-getty` is stopped and masked are queued and replayed afterwards, never written early.
6. Embeds results in the **serial port log** (see below) and tails serial output for the operator. Serial is no longer the only results path.

Startup **stops and masks** `serial-getty@ttyS0.service` (next to `apt-daily.timer`, `apt-daily-upgrade.timer`, `apt-daily.service`, `apt-daily-upgrade.service`, and `unattended-upgrades`) **before** any output goes to `/dev/ttyS0`, and **before** `apt-get` or `pip`. It then waits for any apt/dpkg lock to clear. Unattended upgrades restarting rsyslog/journald previously cut off serial RESULTS_B64 (observed on an L4 run 2026-12-13 ~21:49 UTC). `serial-getty` racing `/dev/ttyS0` caused `tee: /dev/ttyS0: Input/output error` about 5s after getty took the port, and a long-lived `tee` then dropped serial (and `RESULTS_B64`). The local log `/var/log/gutenberg-startup.log` is the **full record**. Serial writes **reopen `/dev/ttyS0` per line** so a hangup or EIO cannot stop later serial output.

After saving serial output to a file:

```bash
./scripts/extract_gcp_results.sh /path/to/serial.log ./gcp-out
```

That unpacks `data/corpus_manifest.json` and `artifacts/run_receipt.json` when present.

Durable copy (does not depend on serial):

```bash
PROJECT_ID=<PROJECT_ID> ./scripts/fetch_results.sh <instance> [./gcp-out/<instance>]
```

That downloads `gs://${PROJECT_ID}-gutenberg-results/<instance>/` (receipt, manifest, results tar, startup log) with `gsutil`. The bucket is private to the project; fetch uses the operator's credentials.

**Do not run this from CI.** The operator runs it manually on GCP.

### Wall-time estimate

Before launching, run `python -m gutenberg_experiment.pipeline.profile_run` locally or in CI. The report projects for **`e2-highmem-4`** (the launcher default): Transformer from micro-benchmark throughput (no artificial throughput *ceiling*), n-gram and test stages from **measured full-corpus** wall times on e2-standard-2 **without** vCPU scaling (single-threaded Python), plus measured tokenizer/encode/manifest constants. Expect roughly **80+ minutes** total when training hits the 60-minute cap. If `under_vm_timeout` is false, the projection exceeds the **105-minute** experiment timeout — do not shorten the PASS_BAR training limits; revisit ops shape or scope. Machine type is an **ops** choice documented in [AMENDMENTS.md](./AMENDMENTS.md), not in PASS_BAR.md.

Full runs log `NGRAM peak_rss_mib=…` on serial output when n-gram fitting completes. The run receipt records **peak RSS per pipeline stage** in `stage_peak_rss_mib`.

## Results in the serial log

When the experiment finishes, the startup script prints:

- `EXPERIMENT_EXIT=<code>` — exit status from the timed experiment run.
- `SHA256 corpus_manifest.json <hex>` and `SHA256 tokenizer.json <hex>` (or `MISSING`).
- A base64-encoded `tar.gz` of `data/corpus_manifest.json` and `artifacts/run_receipt.json` between:

```text
===RESULTS_B64_BEGIN===
...
===RESULTS_B64_END===
```

Use `scripts/extract_gcp_results.sh` to decode and extract those files locally.

If you poll serial output (for example every 15 seconds), **keep capturing through the `RESULTS_HOLD_START` line** — the VM stays up for the printed number of seconds after the `RESULTS_B64` block before self-delete.

If serial capture still misses the block (syslog/journald restart, dropped `tail-serial-port-output`), use `scripts/fetch_results.sh` against the Cloud Storage prefix. Milestone uploads (post-preflight hard gate, after each arm, EXIT trap) keep a durable copy even if the VM is hard-killed later. A `gcs_upload_failed` abort still packages `RESULTS_B64` on serial.

## Network egress (operator responsibility)

The repository does **not** configure VPC firewall rules. For least-privilege egress, restrict the VM’s outbound traffic to:

| Destination | Purpose |
|-------------|---------|
| Debian apt mirrors | `python3`, `pip`, system packages |
| `pypi.org` / `files.pythonhosted.org` | Python dependencies (`tokenizers`, `numpy`, etc.) |
| `download.pytorch.org` | PyTorch wheels: **CPU index** on the default VM; **CUDA `cu124` index** in GPU mode (not the CPU index) |
| `*.gutenberg.org` | Project Gutenberg ebook downloads per [robot policy](https://www.gutenberg.org/policy/robot_access.html) |
| Google APIs used by `gcloud` | Instance self-delete (`compute.googleapis.com`) and results upload (`storage.googleapis.com`) |

Block general internet access if your organization requires it; the experiment does not need other hosts.

## Security

- No service account keys or secrets are stored in the repository.
- The VM uses the **default compute service account** with scopes **`compute-rw,storage-rw`** (enough to delete its own instance and write the results prefix — not full `cloud-platform`). Self-delete uses the Compute Engine REST API with the metadata access token (the Debian image does not ship the `gcloud` CLI). Results upload prefers `gsutil` when present and otherwise uses the GCS JSON API with the same metadata token. The results bucket is **not** made public.
- Source code is delivered via metadata from the operator checkout; the private GitHub repo is never contacted from the VM.
- Gutenberg downloads use public HTTPS URLs per Project Gutenberg policy.

## PyTorch on CPU (and CUDA in GPU mode)

`pyproject.toml` pins `torch>=2.2` without a CPU extra. The default GCP startup script installs PyTorch from `https://download.pytorch.org/whl/cpu` **before** `pip install -e ".[dev]"` so pip does not pull large CUDA wheels. CI uses the same CPU index.

In GPU mode the startup script uses `https://download.pytorch.org/whl/cu124` instead, then sets `GUTENBERG_DEVICE=cuda` (equivalent to `gutenberg-exp run --device cuda`). `auto` picks CUDA when `torch.cuda.is_available()` is true and CPU otherwise; the experiment default remains **CPU** even if a GPU is present.