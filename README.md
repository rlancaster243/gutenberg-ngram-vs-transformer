# gutenberg-ngram-vs-transformer

Project Slim → Books (v1): ~5M-parameter causal Transformer vs smoothed n-gram on 30 U.S. public-domain English fiction books from [Project Gutenberg](https://www.gutenberg.org/), with compute on **Google Cloud** (CPU). An exploratory **nanochat** arm (vendored [karpathy/nanochat](https://github.com/karpathy/nanochat) subset) trains a third small GPT and reports **bits-per-byte** alongside the original nats/token metrics.

## Quick start

```bash
pip install -e ".[dev]"
python -m gutenberg_experiment.cli build-manifest   # once: freezes splits + sha256
python -m gutenberg_experiment.cli canary             # wiring check (fixtures)
./scripts/run_experiment.sh                         # full comparison + receipt
ARMS=nanochat,ngram ./scripts/run_experiment.sh     # exploratory: nanochat + n-gram only
ARMS=ngram,nanochat ./scripts/run_gcp.sh PROJECT REGION  # same subset on a GCP VM
```

Docs: [docs/EXPERIMENT.md](docs/EXPERIMENT.md), [docs/PASS_BAR.md](docs/PASS_BAR.md), [docs/GCP.md](docs/GCP.md).

## License

MIT, see [LICENSE](LICENSE). third_party/nanochat keeps its own MIT license.
