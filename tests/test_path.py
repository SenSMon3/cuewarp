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
