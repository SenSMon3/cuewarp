"""Match binary speech tracks. Positive offsets move subtitles later."""

from __future__ import annotations

import numpy as np


def dots(template, signal):
    """Sliding inner products, without materializing a window matrix."""
    m, n = len(template), len(signal)
    if not m or n < m:
        raise ValueError("the template must fit inside the search region")
    size = 1 << (int(m + n - 1) - 1).bit_length()
    x = np.fft.rfft(template[::-1], size)
    y = np.fft.rfft(signal, size)
    return np.fft.irfft(x * y, size)[m - 1 : n].copy()
