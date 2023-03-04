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
