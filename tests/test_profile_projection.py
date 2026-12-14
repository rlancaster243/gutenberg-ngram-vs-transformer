"""Sanity check CPU profile extrapolation (fast settings for CI)."""

from gutenberg_experiment.constants import TRANSFORMER_MAX_TRAIN_TOKENS
from gutenberg_experiment.pipeline.profile_run import (
    MEASURED_NGRAM_FIT_TUNE_WALL_SECONDS_E2_STD2,
    MEASURED_TEST_EVAL_WALL_SECONDS_E2_STD2,
    profile_pipeline,
    VM_EXPERIMENT_TIMEOUT_SECONDS,
)


def test_profile_pipeline_returns_extrapolation():
    report = profile_pipeline(repeat=2, train_cap_tokens=1024, seed=0)
    assert report.projected_total_seconds_e2_standard_4 > 0
    assert "transformer_train" in report.stages
    assert "ngram_tune_fit" in report.stages
    assert "test_eval" in report.stages
    assert report.assumptions["transformer_batch_size"].startswith("16")
    assert report.assumptions["full_train_tokens_budget"] == str(TRANSFORMER_MAX_TRAIN_TOKENS)
    assert "sequential" in report.assumptions.get("pipeline_layout", "").lower()
    assert "measured_profile_tokens_per_second_e2_std4" in report.assumptions
    assert "prod_tokens" not in report.assumptions
    assert report.assumptions["gce_machine_type"].startswith("e2-highmem-4")

    ngram = report.stages["ngram_tune_fit"]
    assert ngram.extrapolated_seconds_full == MEASURED_NGRAM_FIT_TUNE_WALL_SECONDS_E2_STD2
    assert "measured full-corpus" in ngram.extrapolation_source.lower()
    assert "single-threaded" in ngram.extrapolation_source.lower()
    test_stage = report.stages["test_eval"]
    assert test_stage.extrapolated_seconds_full == MEASURED_TEST_EVAL_WALL_SECONDS_E2_STD2

    full_report = profile_pipeline(repeat=40, train_cap_tokens=8_192, seed=0)
    assert full_report.under_vm_timeout == (
        full_report.projected_total_seconds_e2_standard_4 <= VM_EXPERIMENT_TIMEOUT_SECONDS
    )
    assert full_report.under_vm_timeout is True