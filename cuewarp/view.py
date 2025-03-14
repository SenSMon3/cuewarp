from __future__ import annotations

from .record import ranges


def timeline(info, cues, speech):
    tick = info["config"]["tick_ms"]
    return {
        **info,
        "cues": [[c.start, c.end] for c in cues],
        "speech": [[a * tick, b * tick] for a, b in ranges(speech)],
    }
