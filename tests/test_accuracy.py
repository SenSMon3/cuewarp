from pathlib import Path

import numpy as np
import pytest
from cuewarp import Cue
from cuewarp.align import Config, align
from cuewarp.track import activity


def scenes(rng):
    cues, target, offsets = [], [], []
    for j in range(6):
        lag = int(rng.integers(-65, 65)) * 20
        offsets.append(lag)
        start = 2000 + 19000 * j
        for i in range(6):
            at = start + i * 1800 + int(rng.integers(0, 16)) * 20
            cue = Cue(at, at + int(rng.integers(18, 68)) * 20, "A")
            cues.append(cue)
            if i == 2:
                cues.append(Cue(at + 60, at + 1220, "B"))
        target.extend(c.moved(lag) for c in cues[-7:])
    return cues, np.pad(activity(target, 20), (0, 160)), offsets


@pytest.mark.parametrize("seed", range(8))
def test_random_cuts(seed):
    cues, signal, truth = scenes(np.random.default_rng(seed))
    fit = align(cues, signal, Config(window_ms=12500, max_shift_ms=2000, penalty=0))
    assert [s.offset for s in fit.steps] == truth


def test_close_shifts_share_a_window_offset():
    cues, signal, truth = scenes(np.random.default_rng(7))
    smooth = align(cues, signal, Config(window_ms=12500, max_shift_ms=2000, penalty=0.1))
    assert truth[3:5] == [1260, 1220]
    assert [s.offset for s in smooth.steps[3:5]] == [1260, 1260]


def test_noise():
    rng = np.random.default_rng(725)
    errors = []
    for _ in range(20):
        cues, bits, truth = scenes(rng)
        bits ^= rng.random(len(bits)) < 0.08
        fit = align(cues, bits, Config(window_ms=12500, max_shift_ms=2000, penalty=0.1))
        assert len(fit.steps) == len(truth)
        errors.extend(abs(s.offset - t) for s, t in zip(fit.steps, truth))
    assert np.quantile(errors, 0.95) <= 40


def test_checked_in_sample():
    import json

    from cuewarp.record import report, restore
    from cuewarp.track import loads

    folder = Path(__file__).resolve().parents[1] / "examples"
    bits, tick = restore(json.loads((folder / "speech.json").read_text("utf-8")))
    cfg = Config(tick, window_ms=14500, max_shift_ms=3800)
    fit = align(loads((folder / "train.srt").read_text("utf-8")), bits, cfg)
    assert report(fit, cfg, {}, (1, 1)) == json.loads((folder / "map.json").read_text("utf-8"))
