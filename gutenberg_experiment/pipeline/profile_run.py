"""CPU timing profile at reduced scale with extrapolation to full corpus."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from gutenberg_experiment.constants import (
    FIXTURES_DIR,
    MAX_SEQ_LEN,
    TRANSFORMER_MAX_TRAIN_TOKENS,
    TRANSFORMER_MAX_WALL_SECONDS,
    VOCAB_SIZE,
)
from gutenberg_experiment.data.manifest import CorpusManifest
from gutenberg_experiment.eval.score import score_ngram_on_targets, score_transformer_batched
from gutenberg_experiment.eval.targets import collect_test_targets
from gutenberg_experiment.models.ngram import fit_tune_with_peak_rss
from gutenberg_experiment.models.transformer import TransformerConfig
from gutenberg_experiment.pipeline.run import ensure_manifest
from gutenberg_experiment.tokenizer.train import load_tokenizer, train_tokenizer
from gutenberg_experiment.training.dataset import encode_corpus
from gutenberg_experiment.training.train_transformer import (
    configure_torch_cpu_threads,
    train_transformer,
)

CANARY_CATALOG = Path(__file__).resolve().parents[2] / "data" / "canary_catalog.json"
PROFILE_MANIFEST = Path(__file__).resolve().parents[2] / "artifacts" / "profile_manifest.json"

# Full-run token budgets (pre-registered Transformer cap + measured full-corpus encode scale).
FULL_TRAIN_TOKENS = TRANSFORMER_MAX_TRAIN_TOKENS
# Measured full 20-book train encode on prior manifest builds (~5.27M tokens after 8k BPE).
FULL_TRAIN_ENCODE_TOKENS_ESTIMATE = 5_270_000
FULL_TEST_SCORED_TOKENS_ESTIMATE = 380_000

E2_VCPU = 4
# Observed on e2-standard-2: ~180s for 30-book manifest fetch.
FULL_MANIFEST_BUILD_SECONDS = 180.0
# Measured full-corpus tokenizer train on e2-standard-2 (~5 min wall).
FULL_TOKENIZER_SECONDS = 300.0
# Measured full train+val encode on e2-standard-2.
FULL_ENCODE_SECONDS = 75.0
# Measured full-corpus n-gram fit+tune wall on e2-standard-2 (2 vCPU); not from canary micro-bench.
MEASURED_NGRAM_FIT_TUNE_WALL_SECONDS_E2_STD2 = 580.0
# Measured full-corpus test scoring (5 books) on e2-standard-2.
MEASURED_TEST_EVAL_WALL_SECONDS_E2_STD2 = 99.0
# GitHub Actions micro-bench vs e2-standard-4 CPU throughput (conservative).
E2_STD4_CPU_SLOWDOWN = 1.15

VM_EXPERIMENT_TIMEOUT_SECONDS = 105 * 60


@dataclass
class StageTiming:
    wall_seconds: float
    measured_tokens: int
    extrapolated_seconds_full: float
    extrapolation_source: str


@dataclass
class ProfileReport:
    scale_factor_text_repeat: int
    measured_train_tokens: int
    stages: dict[str, StageTiming]
    projected_total_seconds_e2_standard_4: float
    projected_total_minutes: float
    under_vm_timeout: bool
    assumptions: dict[str, str]

    def to_json(self) -> dict:
        return asdict(self)


def _repeat_texts(texts: list[str], repeat: int) -> list[str]:
    return [t * repeat for t in texts]


def profile_pipeline(*, repeat: int = 40, train_cap_tokens: int = 120_000, seed: int = 0) -> ProfileReport:
    """Run scaled pipeline on canary fixtures; extrapolate to full-corpus budgets on e2-standard-4."""
    os.environ.setdefault("TORCH_NUM_THREADS", str(E2_VCPU))
    configure_torch_cpu_threads()
    fixture_dir = FIXTURES_DIR / "canary"
    ensure_manifest(
        manifest_path=PROFILE_MANIFEST,
        catalog_path=CANARY_CATALOG,
        rebuild=True,
        fixture_dir=fixture_dir,
        use_network=False,
    )
    manifest = CorpusManifest.load(PROFILE_MANIFEST)
    from gutenberg_experiment.data.corpus import texts_for_split

    train_texts = _repeat_texts([t for _, t in texts_for_split(manifest, "train", fixture_dir=fixture_dir)], repeat)
    val_texts = [t for _, t in texts_for_split(manifest, "validation", fixture_dir=fixture_dir)]
    test_text = val_texts[0][: max(len(val_texts[0]) // 4, 2000)]

    stages: dict[str, StageTiming] = {}

    t0 = time.perf_counter()
    tokenizer, _ = train_tokenizer(
        manifest,
        fixture_dir=fixture_dir,
        vocab_size=min(VOCAB_SIZE, 1024),
        out_dir=PROFILE_MANIFEST.parent / "profile_tokenizer",
    )
    tokenizer = load_tokenizer(PROFILE_MANIFEST.parent / "profile_tokenizer" / "tokenizer.json")
    tok_s = time.perf_counter() - t0
    stages["tokenizer"] = StageTiming(
        tok_s,
        0,
        FULL_TOKENIZER_SECONDS,
        "measured full-corpus tokenizer train ~300s on e2-standard-2 (docs/GCP.md ops note)",
    )

    t0 = time.perf_counter()
    train_ids = encode_corpus(tokenizer, train_texts)
    val_ids = encode_corpus(tokenizer, val_texts)
    train_seqs = [encode_corpus(tokenizer, [t]) for t in train_texts]
    val_seqs = [encode_corpus(tokenizer, [t]) for t in val_texts]
    enc_s = time.perf_counter() - t0
    stages["encode_corpus"] = StageTiming(
        enc_s,
        len(train_ids),
        FULL_ENCODE_SECONDS,
        "measured full train+val encode ~75s on e2-standard-2",
    )

    device = torch.device("cpu")
    micro_seq = min(MAX_SEQ_LEN, 64)
    profile_cfg = TransformerConfig(
        vocab_size=min(VOCAB_SIZE, 512),
        d_model=64,
        n_heads=2,
        n_layers=2,
        d_ff=256,
        max_seq_len=micro_seq,
    )
    t0 = time.perf_counter()
    model, stats = train_transformer(
        train_texts,
        val_texts,
        tokenizer,
        seed=seed,
        device=device,
        train_ids=train_ids,
        val_ids=val_ids,
        batch_size=4,
        max_tokens=train_cap_tokens,
        max_wall_seconds=10_000.0,
        cfg=profile_cfg,
        seq_len=micro_seq,
    )
    tr_s = time.perf_counter() - t0

    from gutenberg_experiment.models.transformer import CausalTransformerLM, default_config_for_budget

    prod = CausalTransformerLM(default_config_for_budget())
    profile_m = CausalTransformerLM(profile_cfg)
    param_ratio = prod.count_parameters() / max(profile_m.count_parameters(), 1)
    measured_tok_per_s = (stats.tokens_processed / max(tr_s, 1e-6)) / max(param_ratio**0.85, 1.0)
    measured_tok_per_s /= E2_STD4_CPU_SLOWDOWN
    train_tokens_budget = min(FULL_TRAIN_TOKENS, FULL_TRAIN_ENCODE_TOKENS_ESTIMATE)
    if measured_tok_per_s > 0:
        token_limited_s = train_tokens_budget / measured_tok_per_s
    else:
        token_limited_s = float(TRANSFORMER_MAX_WALL_SECONDS) * 2.0
    full_train_s = min(float(TRANSFORMER_MAX_WALL_SECONDS), token_limited_s)
    stages["transformer_train"] = StageTiming(
        tr_s,
        stats.tokens_processed,
        full_train_s,
        (
            f"micro-bench {stats.tokens_processed} tokens in {tr_s:.2f}s on CI; "
            f"param_ratio^{{0.85}}={param_ratio**0.85:.2f}; e2_std4_slowdown={E2_STD4_CPU_SLOWDOWN}; "
            f"cap min(60m, {train_tokens_budget} tok / {measured_tok_per_s:.1f} tok/s)"
        ),
    )

    t0 = time.perf_counter()
    _cfg, _ngram, peak_rss = fit_tune_with_peak_rss(train_seqs, val_seqs, orders=[3, 4, 5, 6, 7])
    ng_s = time.perf_counter() - t0
    stages["ngram_tune_fit"] = StageTiming(
        ng_s,
        len(train_ids),
        MEASURED_NGRAM_FIT_TUNE_WALL_SECONDS_E2_STD2,
        (
            f"measured full-corpus fit+tune {MEASURED_NGRAM_FIT_TUNE_WALL_SECONDS_E2_STD2:.0f}s on e2-standard-2; "
            f"unchanged on e2-standard-4 (single-threaded Python; not canary micro {ng_s:.1f}s)"
        ),
    )

    t0 = time.perf_counter()
    targets = collect_test_targets(tokenizer, [(999, test_text)], max_len=micro_seq)
    _ = score_transformer_batched(model, targets[0], device)
    _ = score_ngram_on_targets(_ngram, targets[0])
    ev_s = time.perf_counter() - t0
    scored = targets[0].num_scored_tokens()
    stages["test_eval"] = StageTiming(
        ev_s,
        scored,
        MEASURED_TEST_EVAL_WALL_SECONDS_E2_STD2,
        (
            f"measured full test eval {MEASURED_TEST_EVAL_WALL_SECONDS_E2_STD2:.0f}s on e2-standard-2; "
            f"unchanged on e2-standard-4 (single-threaded Python; "
            f"not canary sample {ev_s:.2f}s / {scored} tok)"
        ),
    )

    stages["manifest_build"] = StageTiming(
        0.0,
        0,
        FULL_MANIFEST_BUILD_SECONDS,
        "observed ~180s manifest fetch on e2-standard-2",
    )

    projected = sum(s.extrapolated_seconds_full for s in stages.values())

    return ProfileReport(
        scale_factor_text_repeat=repeat,
        measured_train_tokens=len(train_ids),
        stages=stages,
        projected_total_seconds_e2_standard_4=projected,
        projected_total_minutes=projected / 60.0,
        under_vm_timeout=projected <= VM_EXPERIMENT_TIMEOUT_SECONDS,
        assumptions={
            "full_train_tokens_budget": str(FULL_TRAIN_TOKENS),
            "full_train_encode_tokens_estimate": str(FULL_TRAIN_ENCODE_TOKENS_ESTIMATE),
            "full_test_scored_tokens_estimate": str(FULL_TEST_SCORED_TOKENS_ESTIMATE),
            "manifest_build_seconds": str(FULL_MANIFEST_BUILD_SECONDS),
            "e2_std4_cpu_slowdown": str(E2_STD4_CPU_SLOWDOWN),
            "pipeline_layout": "transformer training then n-gram fit+tune (sequential, no overlap)",
            "e2_vcpu": str(E2_VCPU),
            "torch_num_threads": f"{E2_VCPU} via TORCH_NUM_THREADS default in scripts/run_gcp.sh",
            "transformer_batch_size": "16 (code default; not pinned in PASS_BAR.md — see docs/AMENDMENTS.md)",
            "measured_profile_tokens_per_second_e2_std4": f"{measured_tok_per_s:.1f}",
            "vm_experiment_timeout_seconds": str(VM_EXPERIMENT_TIMEOUT_SECONDS),
            "gce_machine_type": "e2-highmem-4 (ops default in scripts/run_gcp.sh; not pre-registered in PASS_BAR.md)",
            "profile_ngram_peak_rss_mib_micro": f"{peak_rss:.1f}",
            "ngram_fit_tune_seconds_source": f"measured {MEASURED_NGRAM_FIT_TUNE_WALL_SECONDS_E2_STD2}s@e2-standard-2",
            "test_eval_seconds_source": f"measured {MEASURED_TEST_EVAL_WALL_SECONDS_E2_STD2}s@e2-standard-2",
        },
    )


def main() -> None:
    report = profile_pipeline()
    print(json.dumps(report.to_json(), indent=2))


if __name__ == "__main__":
    main()