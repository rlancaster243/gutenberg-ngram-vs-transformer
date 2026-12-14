"""3-book wiring canary (2 train / 1 validation, no test)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import optim

from gutenberg_experiment.constants import ARTIFACTS_DIR, FIXTURES_DIR, MAX_SEQ_LEN
from gutenberg_experiment.data.manifest import CorpusManifest
from gutenberg_experiment.eval.score import score_ngram_on_targets, score_transformer_batched
from gutenberg_experiment.eval.targets import assert_identical_target_tensors, build_scoring_windows, tokenize_book
from gutenberg_experiment.models.ngram import SmoothedNGram
from gutenberg_experiment.models.transformer import CausalTransformerLM, TransformerConfig, cross_entropy_nats
from gutenberg_experiment.pipeline.run import ensure_manifest
from gutenberg_experiment.tokenizer.train import load_tokenizer, round_trip_check, train_tokenizer
from gutenberg_experiment.training.dataset import encode_corpus, infinite_batches


CANARY_CATALOG = Path(__file__).resolve().parents[2] / "data" / "canary_catalog.json"
CANARY_MANIFEST = ARTIFACTS_DIR / "canary_manifest.json"


@dataclass
class CanaryReport:
    round_trip_ok: bool
    overfit_ok: bool
    identical_targets_ok: bool
    steps_100_wall_seconds: float
    transformer_param_count: int

    def to_json(self) -> dict:
        return asdict(self)


def run_canary(*, fixture_dir: Path | None = None, seed: int = 0) -> CanaryReport:
    fixture_dir = fixture_dir or (FIXTURES_DIR / "canary")
    ensure_manifest(
        manifest_path=CANARY_MANIFEST,
        catalog_path=CANARY_CATALOG,
        rebuild=True,
        fixture_dir=fixture_dir,
        use_network=False,
        expected_sha256=None,
    )
    manifest = CorpusManifest.load(CANARY_MANIFEST)
    tokenizer, _ = train_tokenizer(manifest, fixture_dir=fixture_dir, vocab_size=512, out_dir=ARTIFACTS_DIR / "canary_tokenizer")
    tokenizer = load_tokenizer(ARTIFACTS_DIR / "canary_tokenizer" / "tokenizer.json")

    from gutenberg_experiment.data.corpus import texts_for_split

    train_texts = [t for _, t in texts_for_split(manifest, "train", fixture_dir=fixture_dir)]
    val_texts = [t for _, t in texts_for_split(manifest, "validation", fixture_dir=fixture_dir)]

    round_trip_check(tokenizer, train_texts[0])
    round_trip_ok = True

    cfg = TransformerConfig(vocab_size=512, d_model=64, n_heads=2, n_layers=2, d_ff=256, max_seq_len=64)
    device = torch.device("cpu")
    torch.manual_seed(seed)
    model = CausalTransformerLM(cfg).to(device)
    train_ids = encode_corpus(tokenizer, train_texts)
    batch_iter = infinite_batches(train_ids, batch_size=2, seq_len=cfg.max_seq_len, seed=seed)
    inp, lab = next(batch_iter)
    inp, lab = inp.to(device), lab.to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(400):
        opt.zero_grad()
        loss = cross_entropy_nats(model(inp), lab)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        final = cross_entropy_nats(model(inp), lab).item()
    overfit_ok = final < 0.5

    val_ids = tokenize_book(tokenizer, val_texts[0])
    tgt_a = build_scoring_windows(val_ids, book_id=1, max_len=cfg.max_seq_len)
    tgt_b = build_scoring_windows(val_ids, book_id=1, max_len=cfg.max_seq_len)
    assert_identical_target_tensors(tgt_a, tgt_b)
    ngram = SmoothedNGram(order=3)
    ngram.fit_corpus([train_ids])
    _ = score_transformer_batched(model, tgt_a, device)
    _ = score_ngram_on_targets(ngram, tgt_a)
    identical_targets_ok = True

    t0 = time.perf_counter()
    model.train()
    steps = 0
    batch_iter = infinite_batches(train_ids, batch_size=2, seq_len=cfg.max_seq_len, seed=seed + 1)
    for _ in range(100):
        inp, lab = next(batch_iter)
        inp, lab = inp.to(device), lab.to(device)
        opt.zero_grad()
        cross_entropy_nats(model(inp), lab).backward()
        opt.step()
        steps += 1
    step_time = time.perf_counter() - t0

    return CanaryReport(
        round_trip_ok=round_trip_ok,
        overfit_ok=overfit_ok,
        identical_targets_ok=identical_targets_ok,
        steps_100_wall_seconds=step_time,
        transformer_param_count=model.count_parameters(),
    )


@dataclass
class NanochatCanaryReport:
    loss_decreased: bool
    final_loss_finite: bool
    bpb_hand_example_ok: bool
    depth: int
    param_non_embedding: int
    steps: int

    def to_json(self) -> dict:
        return asdict(self)


def run_nanochat_canary(*, seed: int = 0) -> NanochatCanaryReport:
    import math

    from gutenberg_experiment.eval.bpb import bits_per_byte_from_nats
    from gutenberg_experiment.nanochat import ensure_nanochat_importable

    hand_bpb = bits_per_byte_from_nats(4.0, 4)
    hand_ok = abs(hand_bpb - (4.0 / (math.log(2) * 4))) < 1e-9

    ensure_nanochat_importable()
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.hyperparams import model_dims_from_depth
    from nanochat.loss_eval import evaluate_bpb

    depth = 2
    dims = model_dims_from_depth(depth, aspect_ratio=32, head_dim=64)
    vocab = 256
    seq_len = 32
    config = GPTConfig(
        sequence_len=seq_len,
        vocab_size=vocab,
        n_layer=depth,
        n_head=dims.num_heads,
        n_kv_head=dims.num_heads,
        n_embd=dims.model_dim,
        window_pattern="L",
    )
    device = torch.device("cpu")
    torch.manual_seed(seed)
    model = GPT(config)
    model.init_weights()
    model.to(device)
    ne = model.num_scaling_params()["transformer_matrices"] + model.num_scaling_params()["lm_head"]

    token_bytes = torch.zeros(vocab, dtype=torch.int64)
    for i in range(vocab):
        token_bytes[i] = len(bytes([i % 256]))

    def batch_iter():
        rng = torch.Generator().manual_seed(seed)
        while True:
            x = torch.randint(0, vocab, (2, seq_len), generator=rng)
            y = x.clone()
            yield x, y

    fresh_bpb = evaluate_bpb(model, batch_iter(), steps=3, token_bytes=token_bytes.to(device))

    opt = model.setup_optimizer(matrix_lr=0.05, embedding_lr=0.2, unembedding_lr=0.01)
    losses: list[float] = []
    model.train()
    data = batch_iter()
    for _ in range(30):
        x, y = next(data)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    final_loss = losses[-1]
    loss_decreased = final_loss < losses[0]
    final_finite = final_loss == final_loss and final_loss < 1e6

    expected_untrained = math.log(vocab) / math.log(2)
    hand_ok = hand_ok and abs(fresh_bpb - expected_untrained) < 0.25

    return NanochatCanaryReport(
        loss_decreased=loss_decreased,
        final_loss_finite=final_finite,
        bpb_hand_example_ok=hand_ok,
        depth=depth,
        param_non_embedding=ne,
        steps=len(losses),
    )