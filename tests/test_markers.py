import pytest


@pytest.mark.slow
def test_slow_marker_runs_only_with_runslow(request):
    assert request.config.getoption("--runslow")
