from gutenberg_experiment.models.transformer import CausalTransformerLM, default_config_for_budget
from gutenberg_experiment.constants import TARGET_PARAM_COUNT


def test_param_count_near_5m():
    cfg = default_config_for_budget()
    model = CausalTransformerLM(cfg)
    n = model.count_parameters()
    assert 4_000_000 <= n <= 6_000_000, n
    assert abs(n - TARGET_PARAM_COUNT) / TARGET_PARAM_COUNT < 0.2