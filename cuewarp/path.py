"""Piecewise constant offsets with an explicit cost for changing the shift."""

from __future__ import annotations

import numpy as np


def prefix_best(values):
    """Index of the first maximum in each prefix, including ties at -inf."""
    top = np.maximum.accumulate(values)
    improved = np.r_[True, top[1:] > top[:-1]]
    return np.maximum.accumulate(np.where(improved, np.arange(len(values)), 0))


def solve(scores, gaps, penalty):
    """Return shift indices, with both time and storage O(rows * lags).

    A new shift k may follow any previous shift j <= k + gap. Compare
    the best such switch with the option of keeping k for free.
    """
    rows = np.asarray(scores, dtype=float)
    if rows.ndim != 2 or not rows.size or len(gaps) != len(rows) - 1:
        raise ValueError("one nonempty row per window and one gap per boundary")
    if (
        not np.isfinite(penalty)
        or penalty < 0
        or np.isnan(rows).any()
        or np.isposinf(rows).any()
    ):
        raise ValueError("invalid cost")
    n, width = rows.shape
    offsets = np.arange(width)
    parents = np.empty((n - 1, width), dtype=np.int32)
    prev = rows[0]
    for i, gap in enumerate(gaps):
        if not isinstance(gap, (int, np.integer)) or gap < 0:
            raise ValueError("invalid gap")
        best = prefix_best(prev)[np.minimum(offsets + int(gap), width - 1)]
        switch = prev[best] - penalty
        parents[i] = np.where(switch > prev, best, offsets)
        prev = rows[i + 1] + np.maximum(prev, switch)
    if not np.isfinite(prev).any():
        raise ValueError("no in-range, ordered alignment fits the recording")
    path = [int(prev.argmax())]
    for links in reversed(parents):
        path.append(int(links[path[-1]]))
    return path[::-1]


def prefer_short_shifts(scores):
    """Tie break below the resolution of a meaningful correlation difference."""
    scale = max(1, scores.shape[1] // 2)
    distance = np.abs(np.arange(scores.shape[1]) - scores.shape[1] // 2)
    return np.round(scores, 12) - 1e-10 * distance / scale


def baseline(scores):
    totals = scores.sum(axis=0, keepdims=True)
    if not np.isfinite(totals).any():
        return None
    return int(prefer_short_shifts(totals).argmax())
