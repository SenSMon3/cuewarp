from cuewarp import record


def test_edges():
    assert record.trace([1, 1, 0, 1], 10)["speech"] == [[0, 2], [3, 4]]
    assert record.ranges([0, 0, 0]) == []
