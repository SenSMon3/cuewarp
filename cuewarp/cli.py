"""Command line front end for the detector and alignment solver."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

from . import audio, record


def decoder_flags(parser):
    parser.add_argument("--decoder", choices=("auto", "ffmpeg", "wav"), default="auto")
    parser.add_argument("--stream", type=int, default=0, help="zero-based audio stream")
    parser.add_argument("--mode", type=int, choices=range(4), default=2)
    parser.add_argument("--tick", type=int, choices=(10, 20, 30), default=20)


def capture(args):
    return audio.listen(
        args.reference, args.tick, mode=args.mode, decoder=args.decoder, stream=args.stream
    )


def clock(text):
    try:
        ratio = Fraction(text)
        if not 0.5 <= ratio <= 2:
            raise ValueError
        return ratio.numerator, ratio.denominator
    except (ZeroDivisionError, ValueError) as exc:
        raise argparse.ArgumentTypeError("expected a ratio between 1/2 and 2") from exc


def read_reference(args):
    if args.reference.suffix.lower() == ".json":
        return record.restore(json.loads(args.reference.read_text("utf-8")))
    return capture(args), args.tick


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cuewarp", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    vad = commands.add_parser("listen", help="save speech intervals without the recording")
    vad.add_argument("reference", type=Path)
    vad.add_argument("-o", "--output", type=Path, required=True)
    decoder_flags(vad)
    args = parser.parse_args(argv)
    try:
        bits = capture(args)
        record.write_new([(args.output, record.encode(record.trace(bits, args.tick)))])
        return 0
    except (ValueError, OSError, OverflowError) as exc:
        print(f"cuewarp: {exc}", file=sys.stderr)
        return 1
