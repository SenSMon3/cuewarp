"""Build the SRT and WAV independently so the VAD sees only the final edit."""

import argparse
import wave
from pathlib import Path

import numpy as np
from cuewarp import Cue
from cuewarp.audio import RATE, wav_chunks
from cuewarp.track import dumps

SHIFTS = (640, 2220, -460)
GAPS = [0, 760, 380, 1220, 540, 0, 680, 1380, 620, 780, 0, 1340, 840, 420, 1160]


def trim(filename):
    pcm = np.frombuffer(b"".join(wav_chunks(filename)), dtype="<i2")
    voiced = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 420)
    if not len(voiced):
        raise ValueError(f"silence in {filename}")
    start, end = max(0, voiced[0] - 640), voiced[-1] + 960
    part = pcm[start:end].tobytes()
    return part.ljust((len(part) + 639) // 640 * 640, b"\0")


def stitch(folder, target):
    lines = (Path(__file__).parent / "lines.txt").read_text("utf-8").splitlines()
    lines = [line for line in lines if line]
    cues = []
    clock = 2000
    samples = bytearray()
    for i, line in enumerate(lines):
        if i in (5, 10):
            clock += 7800
        clock += GAPS[i]
        piece = trim(folder / f"line-{i:02}.wav")
        duration = len(piece) // 32
        cues.append(Cue(clock, clock + duration, line))
        start = (clock + SHIFTS[i // 5]) * 32
        if start < len(samples):
            raise ValueError("overlapping audio")
        samples.extend(bytes(start - len(samples)))
        samples.extend(piece)
        clock += duration
    target.mkdir(parents=True, exist_ok=True)
    with (target / "cut.wav").open("xb") as file, wave.open(file, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        wav.writeframes(samples + bytes(64000))
    with (target / "train.srt").open("x", encoding="utf-8", newline="\n") as file:
        file.write(dumps(cues))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    opts = parser.parse_args()
    stitch(opts.folder, opts.target)
