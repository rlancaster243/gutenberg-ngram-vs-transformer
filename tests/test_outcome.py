"""PASS_BAR outcome with owner-approved wall-clock token floor."""

from gutenberg_experiment.constants import (
    TRANSFORMER_MAX_TRAIN_TOKENS,
    TRANSFORMER_MIN_TOKENS_WALL_CLOCK_OUTCOME,
)
from gutenberg_experiment.eval.outcome import finalize_pass_bar
from gutenberg_experiment.training.train_transformer import TrainStats


def _stats(tokens: int, reason: str) -> TrainStats:
    return TrainStats(
        tokens_processed=tokens,
        steps=1,
        wall_seconds=1.0,
        best_val_nats=1.0,
        stopped_reason=reason,
        last_train_loss_nats=1.0,
    )


def test_wall_clock_at_3_7m_tokens_is_not_inconclusive_for_budget_alone():
    metrics = {"pass": False, "transformer_book_wins": 0, "relative_improvement": 0.0}
    out = finalize_pass_bar(
        metrics,
        train_stats=_stats(TRANSFORMER_MIN_TOKENS_WALL_CLOCK_OUTCOME, "wall_clock"),
    )
    assert out["inconclusive_training_budget"] is False
    assert out["outcome"] == "Miss"


def test_wall_clock_below_3_7m_tokens_is_inconclusive():
    metrics = {"pass": False}
    out = finalize_pass_bar(
        metrics,
        train_stats=_stats(TRANSFORMER_MIN_TOKENS_WALL_CLOCK_OUTCOME - 1, "wall_clock"),
    )
    assert out["inconclusive_training_budget"] is True
    assert out["outcome"] == "Inconclusive"
    assert "3,700,000" in str(out["outcome_note"])
    assert "5,000,000" in str(out["outcome_note"])


def test_token_budget_stop_is_not_inconclusive():
    metrics = {"pass": True, "transformer_book_wins": 5, "relative_improvement": 0.1}
    out = finalize_pass_bar(metrics, train_stats=_stats(TRANSFORMER_MAX_TRAIN_TOKENS, "budget"))
    assert out["outcome"] == "Pass"