"""N-gram loss and order selection."""

from gutenberg_experiment.models.ngram import SmoothedNGram, tune_ngram_order


def test_per_token_nats_uses_log_probability_not_raw_prob():
    model = SmoothedNGram(order=2, discount=0.75)
    seq = [10, 20, 10, 20, 10, 20]
    model.fit(seq)
    loss = model.per_token_nats(seq)
    assert loss > 0.0
    # Raw probability subtraction would yield negative values averaged.
    kn_only = 0.0
    for i in range(1, len(seq)):
        history = (seq[i - 1],)
        kn_only -= model._kn_prob(history, seq[i])
    kn_avg = kn_only / (len(seq) - 1)
    assert kn_avg < 0
    assert abs(loss - (-sum(model.logprob(seq[i], (seq[i - 1],)) for i in range(1, len(seq))) / (len(seq) - 1))) < 1e-6


def test_tune_order_picks_lowest_validation_nll():
    # Train memorizes a long deterministic cycle; validation breaks the cycle once.
    train = [[i % 4 for i in range(200)] * 3]
    val = [[0, 1, 2, 99]]
    orders = [2, 3, 5]
    _, prefitted = tune_ngram_order([max(orders)], train, val)
    losses = {o: prefitted.view_order(o).corpus_per_token_nats(val) for o in orders}
    best = min(orders, key=lambda o: losses[o])
    cfg, _ = tune_ngram_order(orders, train, val, prefitted=prefitted)
    assert cfg.order == best
    assert losses[cfg.order] == min(losses.values())