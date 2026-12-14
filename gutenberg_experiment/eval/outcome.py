"""Map test metrics and training stats to PASS_BAR outcomes (with documented amendments)."""

from __future__ import annotations

from gutenberg_experiment.constants import (
    TRANSFORMER_MAX_TRAIN_TOKENS,
    TRANSFORMER_MIN_TOKENS_WALL_CLOCK_OUTCOME,
)
from gutenberg_experiment.training.train_transformer import TrainStats

_INCONCLUSIVE_NOTE_SHORTFALL = (
    "wall_clock cap before minimum training tokens for a conclusive outcome "
    f"({TRANSFORMER_MIN_TOKENS_WALL_CLOCK_OUTCOME:,} of {TRANSFORMER_MAX_TRAIN_TOKENS:,} budget)"
)


def finalize_pass_bar(
    metrics: dict[str, object],
    *,
    train_stats: TrainStats | None,
    integrity_ok: bool = True,
) -> dict[str, object]:
    """Attach outcome label; honor owner-approved wall-clock token floor (see docs/AMENDMENTS.md)."""
    out = dict(metrics)
    out["integrity_ok"] = integrity_ok
    if train_stats is not None:
        out["training_stopped_reason"] = train_stats.stopped_reason
        out["training_tokens_processed"] = train_stats.tokens_processed
        inconclusive_budget = (
            train_stats.stopped_reason == "wall_clock"
            and train_stats.tokens_processed < TRANSFORMER_MIN_TOKENS_WALL_CLOCK_OUTCOME
        )
    else:
        inconclusive_budget = False

    out["inconclusive_training_budget"] = inconclusive_budget
    if not integrity_ok:
        out["outcome"] = "Inconclusive"
        out["outcome_note"] = "data/manifest/scoring integrity check failed"
    elif inconclusive_budget:
        out["outcome"] = "Inconclusive"
        out["outcome_note"] = _INCONCLUSIVE_NOTE_SHORTFALL
    elif out.get("pass"):
        out["outcome"] = "Pass"
        out["outcome_note"] = None
    else:
        out["outcome"] = "Miss"
        out["outcome_note"] = None
    return out