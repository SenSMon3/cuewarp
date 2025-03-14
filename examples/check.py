"""Run from the repository root after installing the package."""

import json
from pathlib import Path
from statistics import mean

from cuewarp.align import Config, align
from cuewarp.record import restore
from cuewarp.track import loads

HERE = Path(__file__).parent


def compare():
    bits, tick = restore(json.loads((HERE / "speech.json").read_text("utf-8")))
    cues = loads((HERE / "train.srt").read_text("utf-8"))
    fit = align(cues, bits, Config(tick, window_ms=14500, max_shift_ms=3800))
    truth = [640] * 5 + [2220] * 5 + [-460] * 5
    offsets = [
        step.offset for step in fit.steps for _ in range(step.window.first, step.window.stop)
    ]
    if len(truth) != len(offsets) or fit.global_offset is None:
        raise ValueError("the expected 15 cues or global baseline are missing")
    single = mean(abs(t - fit.global_offset) for t in truth)
    local = mean(abs(t - lag) for t, lag in zip(truth, offsets))
    print("Estimated offsets (ms)", [s.offset for s in fit.steps])
    print(f"Global MAE     {single:7.1f} ms")
    print(f"Piecewise MAE  {local:7.1f} ms")


if __name__ == "__main__":
    compare()
