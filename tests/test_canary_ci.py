from gutenberg_experiment.pipeline.canary import run_canary


def test_canary_fixture_pipeline():
    report = run_canary(seed=0)
    assert report.round_trip_ok
    assert report.identical_targets_ok
    assert report.steps_100_wall_seconds > 0
    assert report.overfit_ok