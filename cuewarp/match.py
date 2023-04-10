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


def correlation(template, signal):
    """Zero-mean normalized correlation on a binary track, or 0 for silence."""
    x = np.asarray(template, dtype=np.float64)
    y = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or not 0 < len(x) <= len(y):
        raise ValueError("expected two non-empty, one-dimensional tracks")
    n = len(x)
    centered = x - x.mean()
    prefix = np.concatenate(([0.0], y.cumsum()))
    counts = prefix[n:] - prefix[:-n]
    variance = counts * (n - counts) / n
    norm = np.sqrt(np.maximum(0, np.sum(centered**2) * variance))
    raw = dots(centered, y)
    return np.divide(raw, norm, out=np.zeros_like(raw), where=norm > 0).clip(-1, 1)


def search(source, reference, left: int, right: int, radius: int):
    if not 0 <= left < right <= len(source) or radius < 0:
        raise ValueError("invalid search region")
    region = np.zeros(right - left + 2 * radius, dtype=bool)
    a, b = max(0, left - radius), min(len(reference), right + radius)
    if a < b:
        start = a - left + radius
        region[start : start + b - a] = reference[a:b]
    return correlation(source[left:right], region)
