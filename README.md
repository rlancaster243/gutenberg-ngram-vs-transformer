# gutenberg-ngram-vs-transformer

A small comparison of a smoothed n-gram language model against two small neural language models (a Transformer and a vendored nanochat GPT), with a pre-declared pass bar. The Transformer has ~5.3M parameters (5,322,240), and both neural models train under a 5,000,000-token training cap. All three are trained on 30 public-domain English fiction books from [Project Gutenberg](https://www.gutenberg.org/) and scored in bits per byte on five held-out books.

## Question and outcome

**Question.** At a 5,000,000-token training cap, can a small neural language model beat a smoothed n-gram baseline on held-out books by at least 5%?

**Outcome (GPU run 9, seed 42).** No. The order-3 n-gram had the lowest test bits per byte of the three models, and it was best on all five test books. The pre-declared pass bar was missed.

| Model | Mean test bits per byte (lower is better) |
|---|---|
| Smoothed n-gram (order 3) | **1.5613** |
| Transformer | 1.6446 |
| nanochat GPT | 1.7637 |

On the pass-bar metric (mean nats per token, Transformer against n-gram, same tokenizer) the Transformer was 5.31% worse than the n-gram (relative improvement -0.0531) and won 0 of 5 test books. Outcome: **Miss**.

![Test results table: mean and per-book bits per byte for the n-gram, the Transformer and nanochat](docs/img/results_table.png)

## Methods

![Experiment pipeline from book selection to the pass bar](docs/img/pipeline.png)

**Data.** `data/book_catalog.json` lists 30 primary-edition books (one edition per work, no anthologies): 20 train, 5 validation and 5 test. Each work is in exactly one split and authors are disjoint across splits. Texts are downloaded from the Project Gutenberg plain-text cache, the Gutenberg header and footer are stripped, and blank lines are normalized. A frozen manifest (`data/corpus_manifest.json`, built by `build-manifest`) records a sha256 of every cleaned book, so a run can verify it scored the same text. In run 9 the cleaned corpus had 19,595,644 characters in train, 2,352,758 in validation and 2,289,602 in test.

**Tokenizers.** The n-gram and the Transformer share one byte-level BPE tokenizer with a vocabulary of 8192, trained on the train books only. The nanochat arm trains its own byte-level BPE (also vocabulary 8192, train books only). Context length is 256 tokens for every model.

**Smoothed n-gram.** Counts over tokenizer ids with interpolated absolute discounting (discount 0.75) and back-off to shorter histories, ending in a continuation-count unigram (`gutenberg_experiment/models/ngram.py`). Orders 3 to 7 are fit once on the train split and the order is chosen on validation; the selected order was **3**. There is no gradient training and there are no learned weights. See [Models and parameter sizes](#models-and-parameter-sizes).

**Transformer.** A pre-norm causal decoder (4 layers, width 256, 4 heads, feed-forward 1024, GELU, dropout 0.1, learned positions, output projection tied to the token embedding), trained with AdamW (learning rate 3e-4, weight decay 0.01, gradient clipping at 1.0), batch size 16 sequences of 256 tokens. Training stops at the 5,000,000-token training cap or after 60 minutes, whichever comes first. Every 100 steps the validation loss is computed and the best checkpoint is kept for scoring. The configuration comes from `default_config_for_budget()` in `gutenberg_experiment/models/transformer.py`.

**nanochat.** A vendored subset of the nanochat GPT (MIT licensed, pinned to commit `92d63d4`, see `third_party/nanochat`), built at depth 4 with width 256, trained with the model's own optimizer setup at batch size 4 sequences of 256 tokens, under the same two stopping caps. Compute dtype was bf16 and `torch.compile` was on. This arm is exploratory; it is not part of the pass bar.

**Metric.** Bits per byte on the test books: total negative log-likelihood in nats, divided by ln 2 and by the number of UTF-8 bytes of the target tokens. Bits per byte is comparable across tokenizers, so it is the headline for all three arms. Test books are cut into non-overlapping 256-token windows, and the n-gram and the Transformer score identical next-token targets.

**Pass bar.** Fixed in advance in [docs/PASS_BAR.md](docs/PASS_BAR.md). The experiment passes only if the Transformer's unweighted mean test loss (nats per token) is at least 5% lower than the n-gram's, and it is lower on at least 4 of the 5 test books. Owner-approved interpretations are in [docs/AMENDMENTS.md](docs/AMENDMENTS.md).

**Compute.** Run 9 ran on one NVIDIA L4 GPU on a short-lived Google Cloud VM that deletes itself when done. A preflight scores test book 514 with untrained, production-size models and aborts if either arm's peak GPU memory is above 4 GiB (measured: Transformer 231,309,824 bytes, nanochat 269,696,512 bytes). Details are in [docs/GCP.md](docs/GCP.md).

![Cloud GPU run lifecycle from launcher to VM self-delete](docs/img/gcp_lifecycle.png)

## Models and parameter sizes

| Model | Total parameters | Non-embedding parameters | Notes |
|---|---|---|---|
| Transformer | 5,322,240 | 3,159,552 | Width 256, 4 layers, 4 heads, vocabulary 8192. Output projection is tied to the token embedding, so it adds none. Non-embedding excludes the token embedding (2,097,152) and the position embedding (65,536). |
| nanochat GPT | 11,534,418 | 5,242,962 | Depth 4, width 256, vocabulary 8192, 2 heads of 128. The output head is not tied and two layers carry extra value embeddings. Non-embedding is the repository's own definition: blocks (3,145,776) + output head (2,097,152) + scalars (34). Excluded: token embedding (2,097,152) and value embeddings (4,194,304). |
| Smoothed n-gram | not applicable | not applicable | Order 3. It stores counts, not learned weights. The size of its count tables is not recorded in the run receipt. Peak process memory while fitting and tuning orders 3 to 7 was 8185.2 MiB. |

The two neural models use different counting conventions, so compare the blocks: 3,159,040 parameters in the Transformer blocks against 3,145,776 in the nanochat blocks. Most of nanochat's larger total comes from its untied output head and its value embeddings.

The Transformer's total (5,322,240) was computed by instantiating `CausalTransformerLM` with the default configuration used by the run and summing `p.numel()` over its parameters (tied weights counted once). The nanochat counts are recorded in the run receipt and match a fresh build with `build_gpt_for_budget()`. The run code for these models is identical to the code in this repository (only the user-agent URL in `constants.py` differs).

![Transformer architecture with parameter counts](docs/img/arch_transformer.png)

![nanochat GPT architecture with parameter counts](docs/img/arch_nanochat.png)

![Smoothed order-3 n-gram structure](docs/img/arch_ngram.png)

## Training results (GPU run 9)

| Item | Transformer | nanochat | n-gram |
|---|---|---|---|
| Training tokens processed | 5,001,216 | 5,000,192 | not applicable (fit only) |
| Steps | 1,221 (computed: tokens / 4,096) | 4,883 (computed: tokens / 1,024) | not applicable |
| Stopped by | token budget | token budget | not applicable |
| Training wall time | not recorded in the receipt | 1867.3 s | order tuning and fit: 940.6 s (startup log) |
| Peak process memory | 2374.7 MiB (train stage) | 8805.1 MiB (train stage) | 8185.2 MiB (fit and tune) |

Whole run: 3394.5 s of process time. The code does not save model weights, so these runs cannot be queried afterwards.

### Test bits per byte by book (lower is better)

| Gutenberg id | n-gram | Transformer | nanochat |
|---|---|---|---|
| 6133 | **1.5281** | 1.6367 | 1.7207 |
| 2852 | **1.5053** | 1.5733 | 1.7873 |
| 16389 | **1.6028** | 1.6543 | 1.7708 |
| 514 | **1.5916** | 1.6648 | 1.7872 |
| 35 | **1.5787** | 1.6938 | 1.7526 |
| **Test mean** | **1.5613** | 1.6446 | 1.7637 |
| Validation (first validation book only) | **1.7236** | 1.7954 | 1.9061 |

Book titles and authors are in `data/book_catalog.json`. The validation row scores only the first validation book; it is a sanity check, not a mean over all five.

### Pass-bar metric: nats per token (n-gram vs Transformer, same tokenizer)

| Gutenberg id | n-gram | Transformer | Lower loss |
|---|---|---|---|
| 6133 | **4.6183** | 4.9464 | n-gram |
| 2852 | **5.1942** | 5.4290 | n-gram |
| 16389 | **4.8729** | 5.0294 | n-gram |
| 514 | **4.7960** | 5.0167 | n-gram |
| 35 | **4.7991** | 5.1491 | n-gram |
| **Mean** | **4.8561** | 5.1141 | n-gram |

Relative improvement of the Transformer over the n-gram: -0.0531 (a negative value means the Transformer is worse). Transformer book wins: 0 of 5. Integrity checks passed: yes. Full-precision values are in [docs/results/run9_receipt.json](docs/results/run9_receipt.json).

## What this does and does not show

- It shows that, at up to ~11.5M parameters (11,534,418, nanochat) and a 5,000,000-token training cap, a smoothed order-3 n-gram beat both neural models on held-out fiction in bits per byte, on every test book.
- It shows that the pipeline runs end to end on a single cloud GPU and saves its results reliably.
- It does **not** show that neural models cannot win at larger scale. Both neural models were small and trained on a small token budget, on one seed, on five test books.
- The nanochat arm is exploratory, and its tokenizer differs from the other two models; bits per byte is what makes the three scores comparable.
- Per the pass bar, a Miss means the negative result is kept and model size and data are not scaled yet.

## Reproduce

```bash
pip install -e ".[dev]"
python -m gutenberg_experiment.cli build-manifest   # once: freezes splits + sha256
python -m gutenberg_experiment.cli canary             # wiring check (fixtures)
./scripts/run_experiment.sh                         # full comparison + receipt
ARMS=nanochat,ngram ./scripts/run_experiment.sh     # exploratory: nanochat + n-gram only
GPU=l4 ./scripts/run_gcp.sh PROJECT REGION          # same run on one cloud GPU VM
```

The receipt is written to `artifacts/run_receipt.json`. Cloud usage, quotas and result extraction are described in [docs/GCP.md](docs/GCP.md). The figures in `docs/img/` can be rebuilt with `python docs/img/make_figures.py` (needs matplotlib).

Docs: [docs/EXPERIMENT.md](docs/EXPERIMENT.md), [docs/PASS_BAR.md](docs/PASS_BAR.md), [docs/AMENDMENTS.md](docs/AMENDMENTS.md), [docs/GCP.md](docs/GCP.md).

## Repo layout

| Path | Contents |
|---|---|
| `gutenberg_experiment/` | Experiment code: data, tokenizers, models, training, scoring, pipeline |
| `third_party/nanochat/` | Vendored subset of nanochat (MIT), pinned commit |
| `data/` | Book catalogs, canary fixtures, pinned Gutenberg headers |
| `scripts/` | Run, cloud launch, result fetch and extract scripts |
| `tests/` | Unit tests |
| `docs/` | Experiment, pass bar, amendments, cloud notes |
| `docs/img/` | Figures used in this README, plus the script that draws them |
| `docs/results/` | The run 9 receipt that the numbers above come from |

## License

MIT, see [LICENSE](LICENSE). `third_party/nanochat` keeps its own MIT license.
