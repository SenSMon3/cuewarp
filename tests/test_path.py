import numpy as np
import pytest
from cuewarp import path


def test_running_max():
    scores = np.array([-np.inf, -np.inf, 2, 2, 1, 9, 4])
    assert path.prefix_best(scores).tolist() == [0, 0, 2, 2, 2, 5, 5]


def test_jump_vs_gap():
    costs = [[0, 1], [1, 0.2]]
    assert path.solve(costs, [0], 0) == [1, 1]
    assert path.solve(costs, [1], 0.1) == [1, 0]
    assert path.solve(costs, [1], 1) == [1, 1]
    with pytest.raises(ValueError, match="ordered"):
        path.solve([[-np.inf, 1], [1, -np.inf]], [0], 0)


def test_exhaustive():
    from itertools import product

    rng = np.random.default_rng(21)
    for _ in range(50):
        grid = rng.integers(-4, 9, size=(4, 5))
        gaps, penalty = rng.integers(0, 4, size=3), rng.uniform(0, 3)

        def value(route):
            return sum(grid[i, j] for i, j in enumerate(route)) - penalty * sum(
                j != k for j, k in zip(route, route[1:])
            )

        def ordered(route):
            return all(j - k <= g for j, k, g in zip(route, route[1:], gaps))

        found = path.solve(grid, gaps, penalty)
        expected = max(value(r) for r in product(range(5), repeat=4) if ordered(r))
        assert ordered(found)
        assert value(found) == pytest.approx(expected)


def test_silence():
    scores = path.prefer_short_shifts(np.zeros((3, 9)))
    assert path.solve(scores, [0, 0], 0.3) == [4, 4, 4]


def test_global():
    assert path.baseline(np.array([[0, 1, 0.5], [0, 0.3, 0.9]])) == 2
    assert path.baseline(np.array([[-np.inf, 0], [0, -np.inf]])) is None
