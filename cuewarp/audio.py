"""Read one audio stream in bounded chunks, without loading the whole movie."""

from __future__ import annotations

import wave

import numpy as np

RATE = 16_000


def frames(chunks, tick_ms):
    if tick_ms not in (10, 20, 30):
        raise ValueError("unsupported frame duration")
    size = RATE * tick_ms * 2 // 1000
    tail = b""
    for chunk in chunks:
        buf = tail + chunk
        stop = len(buf) - len(buf) % size
        for start in range(0, stop, size):
            yield buf[start : start + size]
        tail = buf[stop:]
    if len(tail) % 2:
        raise ValueError("unpaired byte in PCM input")
    if tail:
        yield tail.ljust(size, b"\0")


def smooth(trace, radius=2):
    bits = np.asarray(trace, dtype=bool)
    if radius < 0 or radius > 50 or bits.ndim != 1:
        raise ValueError("invalid smoothing radius or shape")
    if not len(bits) or not radius:
        return bits.copy()
    prefix = np.pad(bits, (radius + 1, radius)).cumsum()
    size = radius * 2 + 1
    return prefix[size:] - prefix[:-size] > radius


def wav_chunks(filename):
    try:
        with wave.open(str(filename), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                1,
                2,
                RATE,
            ):
                raise ValueError(
                    "expected mono 16-bit 16 kHz PCM WAV, use FFmpeg to convert it"
                )
            while block := audio.readframes(16384):
                yield block
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid WAV file") from exc


def detect(chunks, tick_ms, classifier, *, limit=4_320_000):
    bits = bytearray()
    for data in frames(chunks, tick_ms):
        if len(bits) >= limit:
            raise ValueError("audio exceeds the frame limit")
        bits.append(bool(classifier(data, RATE)))
    if not bits:
        raise ValueError("empty audio stream")
    return np.frombuffer(bits, dtype=np.bool_)
