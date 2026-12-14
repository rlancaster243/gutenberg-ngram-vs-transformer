# Vendored nanochat (subset)

Upstream: [karpathy/nanochat](https://github.com/karpathy/nanochat) (MIT)

**Pinned commit:** `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`

This directory contains a CPU-capable subset used by the Gutenberg experiment nanochat arm:

- `nanochat/gpt.py` — GPT model and `setup_optimizer`
- `nanochat/optim.py` — MuonAdamW (CPU path, no distributed requirement)
- `nanochat/flash_attention.py` — SDPA fallback (no Flash Attention 3 required)
- `nanochat/loss_eval.py` — bits-per-byte evaluation
- `nanochat/common.py` — compute dtype helpers (no CUDA/FP8)
- `nanochat/hyperparams.py` — depth → width rules from `scripts/base_train.py` at the pin

Not vendored: CUDA-only FP8, checkpoint manager, full training scripts, `rustbpe` tokenizer
(BPE for this experiment is trained via Hugging Face `tokenizers` on the train split only).

See `LICENSE` for upstream terms.