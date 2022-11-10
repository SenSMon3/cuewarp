from __future__ import annotations

from dataclasses import dataclass, replace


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
