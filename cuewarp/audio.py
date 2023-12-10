"""Read one audio stream in bounded chunks, without loading the whole movie."""

from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path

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


def ffmpeg_chunks(filename, stream=0):
    if type(stream) is not int or stream < 0:
        raise ValueError("stream must be a non-negative audio index")
    path = Path(filename).resolve(strict=True)
    if not path.is_file():
        raise ValueError("expected a local media file")
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path),
        "-map",
        f"0:a:{stream}",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    with tempfile.TemporaryFile() as log:
        try:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
        except FileNotFoundError as exc:
            raise ValueError("install FFmpeg or use a 16 kHz mono PCM WAV") from exc
        try:
            while chunk := proc.stdout.read(32768):
                yield chunk
            if proc.wait():
                log.seek(0)
                msg = log.read(400).decode(errors="replace").strip()
                raise ValueError("FFmpeg failed: " + msg)
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def listen(filename, tick_ms, *, mode=2, stream=0, decoder="auto", radius=2):
    try:
        import webrtcvad
    except ImportError as exc:
        raise ValueError("install the audio extra with pip install '.[audio]'") from exc
    if mode not in (0, 1, 2, 3) or decoder not in ("auto", "wav", "ffmpeg"):
        raise ValueError("invalid VAD mode or decoder")
    direct = decoder == "wav" or (
        decoder == "auto" and Path(filename).suffix.lower() == ".wav" and stream == 0
    )
    if direct and stream != 0:
        raise ValueError("the WAV decoder has only one stream")
    chunks = wav_chunks(filename) if direct else ffmpeg_chunks(filename, stream)
    try:
        return smooth(detect(chunks, tick_ms, webrtcvad.Vad(mode).is_speech), radius)
    finally:
        chunks.close()
