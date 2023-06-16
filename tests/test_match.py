import numpy as np
import pytest
from cuewarp import Cue, match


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


def test_no_cut_between_overlaps():
    cues = [Cue(t, t + 1500, ".") for t in (500, 4500, 5000, 6200, 11000, 18000)]
    chunks = match.windows(cues, 5000)
    assert len(chunks) >= 2
    assert any(w.first <= 1 and w.stop >= 4 for w in chunks)
    assert [i for w in chunks for i in range(w.first, w.stop)] == list(range(6))


def test_context_at_middle():
    blocks = [match.Window(0, 3, 0, 3010), match.Window(3, 6, 3210, 7010)]
    assert match.bounds(blocks, 0, 10) == (0, 311)
    assert match.bounds(blocks, 1, 10) == (311, 821)


def test_matrix_masks_edges():
    cues = [Cue(0, 20, "x"), Cue(60, 100, "y")]
    scores = match.matrix(cues, match.windows(cues, 500), [1, 0, 0, 1, 1], 20, 2)
    assert np.isfinite(scores[0]).tolist() == [False, False, True, False, False]
    assert scores[0, 2] == pytest.approx(1)


def test_ambiguity():
    row = np.array([0.72, 0.75, 0.60, 0.09, 0.52])
    assert match.margin(row, 1, 2) == pytest.approx(0.23)
    assert match.margin(row, 4, 2) < 0
