"""Kneser-Ney continuation counts (regression for fit() token indexing)."""

from gutenberg_experiment.models.ngram import SmoothedNGram


def test_continuation_counts_current_token_not_previous():
    """Non-repetitive sequence: each token after the first is a continuation once."""
    seq = [5, 6, 7, 8, 9, 1, 2, 3]
    model = SmoothedNGram(order=3)
    model.fit(seq)
    expected = {6: 1, 7: 1, 8: 1, 9: 1, 1: 1, 2: 1, 3: 1}
    assert model.continuation == expected