"""Bits-per-byte helpers match hand-computed examples."""

import math

import torch

from gutenberg_experiment.eval.bpb import bits_per_byte_from_nats


def test_bits_per_byte_hand_sum():
    # Two target tokens: 2 nats each on 3 bytes and 1 byte respectively.
    total_nats = 2.0 + 2.0
    total_bytes = 3 + 1
    got = bits_per_byte_from_nats(total_nats, total_bytes)
    expected = total_nats / (math.log(2) * total_bytes)
    assert abs(got - expected) < 1e-9


def test_evaluate_bpb_uniform_matches_log_vocab():
    from gutenberg_experiment.nanochat import ensure_nanochat_importable

    ensure_nanochat_importable()
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.hyperparams import model_dims_from_depth
    from nanochat.loss_eval import evaluate_bpb

    depth = 1
    dims = model_dims_from_depth(depth, aspect_ratio=32, head_dim=32)
    vocab = 8
    seq = 4
    cfg = GPTConfig(
        sequence_len=seq,
        vocab_size=vocab,
        n_layer=depth,
        n_head=dims.num_heads,
        n_kv_head=dims.num_heads,
        n_embd=dims.model_dim,
        window_pattern="L",
    )
    device = torch.device("cpu")
    model = GPT(cfg)
    model.init_weights()
    model.to(device)
    token_bytes = torch.ones(vocab, dtype=torch.int64)

    def batches():
        while True:
            x = torch.zeros(1, seq, dtype=torch.long)
            y = torch.zeros(1, seq, dtype=torch.long)
            yield x.to(device), y.to(device)

    bpb = evaluate_bpb(model, batches(), steps=2, token_bytes=token_bytes.to(device))
    # Uniform distribution CE = log(vocab) nats/token; 1 byte/token => bpb = log2(vocab)
    expected = math.log(vocab) / math.log(2)
    assert abs(bpb - expected) < 0.15