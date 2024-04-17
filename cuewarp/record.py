"""Plain JSON interchange for reviews. Interval ends are exclusive."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .align import summary


def ranges(bits):
    edges = np.diff(np.r_[0, np.asarray(bits, dtype=np.int8), 0])
    return np.flatnonzero(edges).reshape(-1, 2).tolist()


def trace(bits, tick_ms):
    return {
        "format": "cuewarp-speech/1",
        "tick_ms": tick_ms,
        "frames": len(bits),
        "speech": ranges(bits),
    }


def restore(obj):
    if not isinstance(obj, dict) or obj.get("format") != "cuewarp-speech/1":
        raise ValueError("unknown speech format")
    tick, size = obj.get("tick_ms"), obj.get("frames")
    if type(tick) is not int or tick not in (10, 20, 30):
        raise ValueError("invalid speech frame size")
    if type(size) is not int or not 1 <= size <= 4_320_000:
        raise ValueError("invalid speech length")
    spans = obj.get("speech")
    if not isinstance(spans, list) or len(spans) > size:
        raise ValueError("invalid speech intervals")
    bits = np.zeros(size, dtype=bool)
    end = 0
    for span in spans:
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(type(v) is not int for v in span)
            or not end <= span[0] < span[1] <= size
        ):
            raise ValueError("speech intervals must be ordered, disjoint and in range")
        start, end = span
        bits[start:end] = True
    return bits, tick


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def report(fit, config, locks, ratio):
    rows = []
    for i, step in enumerate(fit.steps):
        rows.append(
            {
                **asdict(step.window),
                "offset_ms": step.offset,
                "score": round(step.score, 5),
                "margin": round(step.margin, 5),
                "flags": list(step.flags),
                "locked": i in locks,
            }
        )
    return {
        "format": "cuewarp-map/1",
        "duration_ms": fit.duration,
        "config": asdict(config),
        "ratio": list(ratio),
        "summary": summary(fit),
        "windows": rows,
    }


def write_new(outputs):
    """Preflight every destination, then rely on exclusive create for races."""
    paths = [Path(p).resolve() for p, _ in outputs]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate output path")
    for dest in paths:
        if dest.exists():
            raise FileExistsError(f"file exists: {dest}")
        if not dest.parent.is_dir():
            raise ValueError(f"missing directory: {dest.parent}")
    for original, text in outputs:
        with Path(original).open("x", encoding="utf-8", newline="") as handle:
            handle.write(text)
