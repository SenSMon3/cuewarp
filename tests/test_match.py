import numpy as np
import pytest
from cuewarp import match


def test_fft_matches_dot_products():
    rng = np.random.default_rng(49)
    for n in (1, 8, 31, 300, 999):
        for m in (1, n // 2 + 1, n):
            x, y = rng.normal(size=m), rng.normal(size=n)
            np.testing.assert_allclose(match.dots(x, y), np.correlate(y, x), atol=1e-10)
    with pytest.raises(ValueError):
        match.dots([1, 2], [1])


def test_normalized():
    a = np.array([0, 1, 1, 0, 1])
    b = np.r_[a, 1 - a, np.zeros(5)]
    score = match.correlation(a, b)
    np.testing.assert_allclose(score[::5], [1, -1, 0], atol=1e-10)
    assert not match.correlation(np.ones(4), b).any()


@pytest.mark.parametrize("lag", [-3, 0, 4])
def test_lag_sign(lag):
    src, ref = np.zeros(30), np.zeros(32)
    src[4:13] = 1
    ref[4 + lag : 13 + lag] = 1
    found = match.search(src, ref, 0, 30, 7)
    assert found.argmax() - 7 == lag
    assert found.max() == pytest.approx(1)
    assert not match.search(src, ref[:3], 10, 30, 2).any()
