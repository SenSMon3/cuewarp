import numpy as np
import pytest
from cuewarp import Cue
from cuewarp.align import Config
from cuewarp.track import activity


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


def example():
    cues, ref = [], []
    for i, shift in enumerate([600, 1800, -400]):
        for pos, dur in [(0, 480), (860, 1080), (2800, 860), (4400, 640)]:
            start = 2000 + i * 10000 + pos
            cues.append(Cue(start, start + dur, "Hello"))
            ref.append(cues[-1].moved(shift))
    return cues, np.pad(activity(ref, 20), (0, 120))


def fit_example(**kwargs):
    from cuewarp.align import align

    cues, ref = example()
    return align(cues, ref, Config(window_ms=8000, max_shift_ms=2200), **kwargs)


def test_add_and_remove():
    fit = fit_example()
    assert [s.offset for s in fit.steps] == [600, 1800, -400]
    assert all(s.score == pytest.approx(1) for s in fit.steps)


def test_low_evidence():
    from cuewarp.align import align

    cues, ref = example()
    result = align(cues, np.zeros_like(ref))
    assert all("weak match" in s.flags for s in result.steps)
    cues = [Cue(3000, 3600, "huh")]
    repeated = activity([Cue(1000, 1600, "?"), Cue(5000, 5600, "?")], 20)
    fit = align(cues, repeated, Config(max_shift_ms=2000))
    assert "ambiguous" in fit.steps[0].flags
    assert "at search limit" in fit.steps[0].flags


def test_apply():
    from cuewarp.align import align, apply

    cues, ref = example()
    assert apply(cues, fit_example())[4].start == 13800
    weak = align(cues, np.zeros_like(ref))
    with pytest.raises(ValueError, match="review"):
        apply(cues, weak)
    assert apply(cues, weak, accept_weak=True) == cues
    with pytest.raises(ValueError):
        apply(cues[:-1], fit_example())


def test_summary():
    from cuewarp.align import summary

    assert summary(fit_example())["changes"] == 2


def test_pin():
    fit = fit_example(locks={1: 780})
    assert fit.steps[1].offset == 780 and not fit.steps[1].flags
    for bad in ({4: 0}, {0: 25}, {1: -9900}):
        with pytest.raises(ValueError):
            fit_example(locks=bad)


def test_limits():
    from cuewarp.align import align

    with pytest.raises(ValueError, match="too large"):
        align(
            [Cue(10000 * i, 10000 * i + 200, "x") for i in range(600)],
            [1, 0],
            Config(window_ms=1000, max_shift_ms=180000, tick_ms=10),
        )
    with pytest.raises(ValueError, match="group"):
        align([Cue(0, 5000000, ".")], [1, 0])
    for bad in ([], [1, 2], [np.nan], [[1]]):
        with pytest.raises(ValueError):
            align([Cue(0, 300, ".")], bad)
