from gutenberg_experiment.pipeline.canary import run_nanochat_canary


def test_nanochat_canary_cpu():
    report = run_nanochat_canary(seed=0)
    assert report.final_loss_finite
    assert report.loss_decreased
    assert report.bpb_hand_example_ok
    assert report.steps >= 10