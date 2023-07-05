import pytest
from cuewarp.align import Config


@pytest.mark.parametrize(
    "opts",
    [
        {"window_ms": 500},
        {"tick_ms": 17},
        {"min_score": 2},
        {"penalty": float("nan")},
        {"max_shift_ms": -1},
    ],
)
def test_settings(opts):
    with pytest.raises(ValueError):
        Config(**opts)
