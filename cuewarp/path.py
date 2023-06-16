"""Piecewise constant offsets with an explicit cost for changing the shift."""

from __future__ import annotations

import numpy as np


def prefix_best(values):
    """Index of the first maximum in each prefix, including ties at -inf."""
    top = np.maximum.accumulate(values)
    improved = np.r_[True, top[1:] > top[:-1]]
    return np.maximum.accumulate(np.where(improved, np.arange(len(values)), 0))
