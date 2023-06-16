import numpy as np
from cuewarp import path


def test_running_max():
    scores = np.array([-np.inf, -np.inf, 2, 2, 1, 9, 4])
    assert path.prefix_best(scores).tolist() == [0, 0, 2, 2, 2, 5, 5]
