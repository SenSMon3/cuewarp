import pytest
from cuewarp import record


def test_edges():
    assert record.trace([1, 1, 0, 1], 10)["speech"] == [[0, 2], [3, 4]]
    assert record.ranges([0, 0, 0]) == []


def test_validation():
    raw = record.trace([1, 0, 1], 20)
    assert record.restore(raw)[0].tolist() == [1, 0, 1]
    for change in (
        {"frames": 10**18},
        {"speech": [[0, 3], [2, 3]]},
        {"speech": [[-1, 2]]},
        {"speech": [[False, 1]]},
        {"tick_ms": 12},
        {"format": "old"},
    ):
        with pytest.raises(ValueError):
            record.restore(raw | change)


def test_nonfinite():
    with pytest.raises(ValueError):
        record.encode({"number": float("nan")})
