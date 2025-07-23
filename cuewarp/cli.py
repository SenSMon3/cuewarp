"""Command line front end for the detector and alignment solver."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

from . import audio, record
from .align import Config, align, apply
from .track import dumps, loads, rescale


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


def parse_locks(values):
    locks = {}
    for pair in values:
        try:
            number, shift = map(int, pair.split("="))
        except ValueError as exc:
            raise ValueError("use --lock WINDOW=OFFSET_MS") from exc
        if number < 1 or number - 1 in locks:
            raise ValueError("window numbers start at 1 and cannot repeat")
        locks[number - 1] = shift
    return locks


def run_fit(args):
    cues = rescale(loads(args.subtitles.read_text("utf-8-sig")), *args.rate)
    bits, tick = read_reference(args)
    config = Config(tick, args.window, args.search, args.penalty)
    locks = parse_locks(args.lock)
    fit = align(cues, bits, config, locks=locks)
    info = record.report(fit, config, locks, args.rate)
    outputs = []
    if args.report:
        outputs.append((args.report, record.encode(info)))
    if args.html:
        from .view import render

        outputs.append((args.html, render(info, cues, bits)))
    if args.output and (not fit.uncertain or args.accept_weak):
        outputs.append((args.output, dumps(apply(cues, fit, accept_weak=args.accept_weak))))
    record.write_new(outputs)
    print(record.encode(info), end="")
    if fit.uncertain and not args.accept_weak:
        print("Review flagged windows. No subtitles written.", file=sys.stderr)
        return 2
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cuewarp", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    vad = commands.add_parser("listen", help="save speech intervals without the recording")
    vad.add_argument("reference", type=Path)
    vad.add_argument("-o", "--output", type=Path, required=True)
    decoder_flags(vad)
    fit = commands.add_parser("fit", help="compare subtitle timing with speech")
    fit.add_argument("subtitles", type=Path)
    fit.add_argument("reference", type=Path, help="speech JSON or local media")
    fit.add_argument("--window", type=int, default=30000, help="target window in ms")
    fit.add_argument("--search", type=int, default=8000, help="maximum offset in ms")
    fit.add_argument("--penalty", type=float, default=0.28, help="cost of switching shifts")
    fit.add_argument("--rate", type=clock, default="1", help="scale timestamps before fitting")
    fit.add_argument("--report", type=Path, help="save a copy of the edit map")
    fit.add_argument("--lock", action="append", default=[], metavar="WINDOW=OFFSET_MS")
    fit.add_argument("-o", "--output", type=Path, help="write adjusted SRT")
    fit.add_argument("--accept-weak", action="store_true", help="allow flagged edits")
    fit.add_argument("--html", type=Path, help="write a standalone timing review")
    decoder_flags(fit)
    args = parser.parse_args(argv)
    try:
        if args.action == "fit":
            return run_fit(args)
        bits = capture(args)
        record.write_new([(args.output, record.encode(record.trace(bits, args.tick)))])
        return 0
    except (ValueError, OSError, OverflowError) as exc:
        print(f"cuewarp: {exc}", file=sys.stderr)
        return 1
