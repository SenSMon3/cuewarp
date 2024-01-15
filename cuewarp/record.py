"""Plain JSON interchange for reviews. Interval ends are exclusive."""

from __future__ import annotations

import numpy as np


def ranges(bits):
    edges = np.diff(np.r_[0, np.asarray(bits, dtype=np.int8), 0])
    return np.flatnonzero(edges).reshape(-1, 2).tolist()


def trace(bits, tick_ms):
    return {
        "format": "cuewarp-speech/1",
        "tick_ms": tick_ms,
        "frames": len(bits),
        "speech": ranges(bits),
    }
