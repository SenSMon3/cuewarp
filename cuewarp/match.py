"""Match binary speech tracks. Positive offsets move subtitles later."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .track import Cue, islands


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


@dataclass(frozen=True)
class Window:
    first: int
    stop: int
    start: int
    end: int


def windows(cues: list[Cue], width_ms: int) -> list[Window]:
    """Prefer a long pause near the target width. Never split a speaker group."""
    if width_ms < 1:
        raise ValueError("window duration must be positive")
    groups = [
        Window(a, b, cues[a].start, max(c.end for c in cues[a:b])) for a, b in islands(cues)
    ]
    result = []
    i = 0
    while i < len(groups):
        first = groups[i]
        target = first.start + width_ms
        j = i + 1
        scores = []
        while j < len(groups):
            gap = groups[j].start - groups[j - 1].end
            middle = groups[j - 1].end + gap // 2
            distance = abs(middle - target)
            if gap >= width_ms // 2:
                scores.append((2 * width_ms, j))
                break
            if 2 * distance <= width_ms:
                scores.append((min(gap, width_ms // 3) * 2 - distance, j))
            if middle > target + width_ms // 2:
                break
            j += 1
        # Let a short tail borrow context from the preceding window.
        split = max(scores)[1] if scores else j
        if (
            split < len(groups)
            and groups[-1].end - first.start < 3 * width_ms // 2
            and groups[split].start - groups[split - 1].end < width_ms // 2
        ):
            split = len(groups)
        result.append(
            Window(first.first, groups[split - 1].stop, first.start, groups[split - 1].end)
        )
        i = split
    return result


def bounds(blocks, i, tick):
    block = blocks[i]
    left, right = block.start - 1200, block.end + 1200
    if i:
        left = max(left, (blocks[i - 1].end + block.start) // 2)
    if i + 1 < len(blocks):
        right = min(right, (block.end + blocks[i + 1].start) // 2)
    return max(0, left // tick), (right + tick - 1) // tick


def matrix(cues, blocks, reference, tick, radius):
    from .track import activity

    source = np.pad(activity(cues, tick), (0, (1200 + tick - 1) // tick))
    offsets = np.arange(-radius, radius + 1) * tick
    scores = np.empty((len(blocks), len(offsets)))
    for i, block in enumerate(blocks):
        left, right = bounds(blocks, i, tick)
        row = search(source, reference, left, right, radius)
        bad = (block.start + offsets < 0) | (block.end + offsets > len(reference) * tick)
        row[bad] = -np.inf
        scores[i] = row
    return scores


def margin(row, selected, separation):
    """Nearby lags are part of the same peak."""
    if separation < 1 or not 0 <= selected < len(row):
        raise ValueError("invalid peak")
    other = row[np.abs(np.arange(len(row)) - selected) >= separation]
    return float(row[selected] - max(0.0, np.max(other, initial=-np.inf)))
