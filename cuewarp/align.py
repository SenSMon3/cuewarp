"""Fit an edit map without touching the original subtitles."""

from __future__ import annotations

import math
from dataclasses import dataclass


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
