from __future__ import annotations

from .record import ranges


def timeline(info, cues, speech):
    tick = info["config"]["tick_ms"]
    return {
        **info,
        "cues": [[c.start, c.end] for c in cues],
        "speech": [[a * tick, b * tick] for a, b in ranges(speech)],
    }


def render(info, cues, bits):
    import json
    from importlib.resources import files

    text = json.dumps(timeline(info, cues, bits), allow_nan=False, separators=(",", ":"))
    page = files("cuewarp").joinpath("timeline.html").read_text("utf-8")
    return page.replace("%%MAP%%", text.replace("<", r"\u003c"))
