"""Fit an edit map without touching the original subtitles."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from . import match, path
from .track import Cue, validate


@dataclass(frozen=True)
class Config:
    tick_ms: int = 20
    window_ms: int = 30000
    max_shift_ms: int = 8000
    penalty: float = 0.28
    min_score: float = 0.32
    min_margin: float = 0.06

    def __post_init__(self):
        if type(self.tick_ms) is not int or self.tick_ms not in (10, 20, 30):
            raise ValueError("frame size must be 10, 20 or 30 ms")
        if type(self.window_ms) is not int or not 1000 <= self.window_ms <= 600000:
            raise ValueError("window must be between 1 and 600 seconds")
        if type(self.max_shift_ms) is not int or not 0 <= self.max_shift_ms <= 180000:
            raise ValueError("shift bound must be between 0 and 180 seconds")
        if not math.isfinite(self.penalty) or self.penalty < 0:
            raise ValueError("expected a non-negative switch cost")
        if not (0 <= self.min_score <= 1 and 0 <= self.min_margin <= 1):
            raise ValueError("confidence limits must be between 0 and 1")

    @property
    def radius(self):
        return self.max_shift_ms // self.tick_ms


@dataclass(frozen=True)
class Estimate:
    window: match.Window
    offset: int
    score: float
    margin: float
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Fit:
    steps: list[Estimate]
    global_offset: int | None
    duration: int

    @property
    def uncertain(self):
        return [i for i, step in enumerate(self.steps) if step.flags]

    @property
    def changes(self):
        return sum(a.offset != b.offset for a, b in zip(self.steps, self.steps[1:]))


def diagnose(config, score, gap, index, row):
    flags = []
    if score < config.min_score:
        flags.append("weak match")
    if gap < config.min_margin:
        flags.append("ambiguous")
    if config.radius and index in (0, len(row) - 1):
        flags.append("at search limit")
    return tuple(flags)


def align(cues: list[Cue], reference, config=Config(), *, locks=None) -> Fit:
    validate(cues)
    samples = np.asarray(reference)
    if samples.ndim != 1 or not len(samples) or not np.isin(samples, [0, 1]).all():
        raise ValueError("expected a nonempty binary speech track")
    blocks = match.windows(cues, config.window_ms)
    tick, radius = config.tick_ms, config.radius
    if len(blocks) * (2 * radius + 1) > 6_000_000:
        raise ValueError("score grid too large, use longer windows or a smaller search")
    if len(samples) > 4_320_000:
        raise ValueError("recording exceeds the frame limit")
    if any(w.end - w.start > 1_800_000 for w in blocks):
        raise ValueError("an inseparable group is longer than 30 minutes")
    rows = match.matrix(cues, blocks, samples, tick, radius)
    global_lag = path.baseline(rows)
    gaps = [(b.start - a.end) // tick for a, b in zip(blocks, blocks[1:])]
    scores = path.prefer_short_shifts(rows)
    locks = {} if locks is None else dict(locks)
    for i, offset in locks.items():
        if type(i) is not int or not 0 <= i < len(blocks):
            raise ValueError("locked window does not exist")
        if type(offset) is not int or offset % tick or abs(offset) > radius * tick:
            raise ValueError("locked offset must be in range and on the frame grid")
        scores[i, np.arange(scores.shape[1]) != radius + offset // tick] = -np.inf
    route = path.solve(scores, gaps, config.penalty)
    steps = []
    for i, (block, idx) in enumerate(zip(blocks, route)):
        gap = match.margin(rows[i], idx, max(1, 400 // tick))
        score = float(rows[i, idx])
        offset = (idx - radius) * tick
        step = Estimate(block, offset, score, gap, diagnose(config, score, gap, idx, rows[i]))
        if i in locks:
            step = replace(step, flags=())
        steps.append(step)
    single = None if global_lag is None else (global_lag - radius) * tick
    return Fit(steps, single, len(samples) * tick)


def apply(cues: list[Cue], fit: Fit, *, accept_weak=False) -> list[Cue]:
    if fit.uncertain and not accept_weak:
        raise ValueError("review flagged windows before applying the edit")
    corrected = []
    last_end = 0
    for step in fit.steps:
        w = step.window
        if (
            w.first != len(corrected)
            or not w.first < w.stop <= len(cues)
            or cues[w.first].start != w.start
            or max(c.end for c in cues[w.first : w.stop]) != w.end
        ):
            raise ValueError("cue boundaries differ from the fit")
        if w.end + step.offset > fit.duration:
            raise ValueError("edit extends past the recording")
        if corrected and w.start + step.offset < last_end:
            raise ValueError("edit crosses an adjacent group")
        corrected.extend(c.moved(step.offset) for c in cues[w.first : w.stop])
        last_end = w.end + step.offset
    if len(corrected) != len(cues):
        raise ValueError("missing subtitle cues")
    validate(corrected)
    return corrected


def summary(fit):
    return {
        "windows": len(fit.steps),
        "changes": fit.changes,
        "review": len(fit.uncertain),
        "global_ms": fit.global_offset,
        "mean_score": round(sum(s.score for s in fit.steps) / len(fit.steps), 5),
    }
