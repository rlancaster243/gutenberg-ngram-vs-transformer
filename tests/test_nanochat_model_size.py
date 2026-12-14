from gutenberg_experiment.nanochat.model import build_gpt_for_budget, assert_param_budget


def test_nanochat_depth_targets_five_million_non_embedding():
    model, info = build_gpt_for_budget()
    assert_param_budget(info)
    assert 3_000_000 <= info.param_non_embedding <= 8_000_000
    assert abs(info.param_non_embedding - 5_000_000) < 2_500_000
    assert info.depth >= 4
    del model