from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import srt


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str
    settings: str = ""

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int:
            raise TypeError("timestamps must be whole milliseconds")
        if not 0 <= self.start < self.end:
            raise ValueError(f"invalid cue range {self.start}..{self.end} ms")

    def moved(self, offset: int) -> Cue:
        return replace(self, start=self.start + offset, end=self.end + offset)


def validate(cues: list[Cue]) -> None:
    if not cues:
        raise ValueError("empty subtitle track")
    if any(a.start > b.start for a, b in zip(cues, cues[1:])):
        raise ValueError("cue starts must be in time order")


def _ms(t: timedelta) -> int:
    return t // timedelta(milliseconds=1)


def loads(text: str) -> list[Cue]:
    try:
        cues = [
            Cue(_ms(s.start), _ms(s.end), s.content, s.proprietary)
            for s in srt.parse(text.lstrip("\ufeff"))
        ]
    except (srt.SRTParseError, OverflowError, AssertionError) as exc:
        raise ValueError("invalid SRT timestamps or cue layout") from exc
    validate(cues)
    return cues


def dumps(cues: list[Cue]) -> str:
    validate(cues)
    return srt.compose(
        (
            srt.Subtitle(
                i,
                timedelta(milliseconds=c.start),
                timedelta(milliseconds=c.end),
                c.text,
                c.settings,
            )
            for i, c in enumerate(cues, 1)
        ),
        reindex=False,
        strict=False,
        eol="\n",
    )


def islands(cues: list[Cue]) -> list[tuple[int, int]]:
    """Return cue index ranges. A chain of overlaps stays in the same block."""
    validate(cues)
    first, stop = 0, cues[0].end
    groups = []
    for i, cue in enumerate(cues[1:], 1):
        if cue.start > stop:
            groups.append((first, i))
            first = i
        stop = max(stop, cue.end)
    return groups + [(first, len(cues))]


def rescale(cues: list[Cue], numerator: int, denominator: int) -> list[Cue]:
    if any(type(n) is not int or n <= 0 for n in (numerator, denominator)):
        raise ValueError("expected a positive clock ratio")

    def scale(ms):
        return (2 * ms * numerator + denominator) // (2 * denominator)

    return [replace(c, start=scale(c.start), end=scale(c.end)) for c in cues]


def activity(cues: list[Cue], tick: int, *, limit: int = 4_320_000) -> np.ndarray:
    validate(cues)
    if type(tick) is not int or tick < 1:
        raise ValueError("invalid frame duration")
    frames = (max(c.end for c in cues) + tick - 1) // tick
    if frames > limit:
        raise ValueError(f"track exceeds {limit} frames")
    edges = np.zeros(frames + 1, dtype=np.int64)
    for cue in cues:
        edges[cue.start // tick] += 1
        edges[(cue.end + tick - 1) // tick] -= 1
    return edges.cumsum()[:-1] > 0
