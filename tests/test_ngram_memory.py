"""N-gram memory footprint regression."""

from gutenberg_experiment.models.ngram import measure_fit_tune_peak_rss_mb


def _synthetic_corpus(n_tokens: int, vocab: int = 256) -> list[list[int]]:
    seq = [i % vocab for i in range(n_tokens)]
    return [seq]


def test_fit_tune_peak_rss_bounded_on_synthetic_corpus():
    train = _synthetic_corpus(120_000)
    val = _synthetic_corpus(8_000)
    peak_mib, wall = measure_fit_tune_peak_rss_mb(train, val, orders=[3, 4, 5])
    assert wall > 0
    # Order-5 counts on 120k tokens should stay well under prior defaultdict regression (~GB-scale).
    assert peak_mib < 512.0, f"unexpected n-gram RSS {peak_mib:.1f} MiB"