# Cuewarp

Cuewarp aligns an SRT file to speech in a recording. It estimates a separate offset for each section, which helps when a cut shifts only part of the track.

[Timing review](https://sensmon3.github.io/cuewarp/) · [Offline viewer](docs/index.html) · [Sample alignment](examples/map.json)

## Align the sample subtitles

Use Python 3.10 or later. The [speech intervals](examples/speech.json) are already included. You can run this example without FFmpeg or a video file.

~~~sh
python -m pip install -e ".[test]"
cuewarp fit examples/train.srt examples/speech.json --window 14500 --search 3800
~~~

The command prints the timing map for [15 cues](examples/train.srt). The [adjusted SRT](examples/adjusted.srt) uses three offsets. Select window 2 in the viewer to compare **Single shift** and **Per window**.

[![Original subtitles and adjusted timing under the detected speech](docs/review.png)](https://sensmon3.github.io/cuewarp/)

The 51.94-second sample uses synthetic speech. Each group of five cues has a known shift. WebRTC VAD detected the speech intervals after the edits.

| Cues | Inserted offset | Recovered | Absolute error |
| --- | ---: | ---: | ---: |
| 1–5 | +640 ms | +680 ms | 40 ms |
| 6–10 | +2220 ms | +2240 ms | 20 ms |
| 11–15 | −460 ms | −400 ms | 60 ms |

`python examples/check.py` measures mean absolute start error on this fixture. The best single shift by summed correlation (−380 ms) gives 1233.3 ms. The local fit gives 40.0 ms. These figures cover the sample only. Background music and overlapping voices can affect speech detection.

## Fit a local track

~~~sh
python -m pip install -e ".[audio]"
cuewarp listen movie.mkv --stream 0 -o speech.local.json
cuewarp fit original.srt speech.local.json --report map.local.json --html review.local.html -o fixed.local.srt
~~~

FFmpeg decodes the requested audio stream. For a mono 16 kHz 16-bit PCM WAV the built-in reader is enough. Use `--decoder ffmpeg` for other WAV formats. The saved speech file stores frame ranges. No recording or dialogue is embedded in the timing report.

## Review uncertain sections

An exit code of 2 from a completed fit means one or more windows need review. The report is still written. To pin the second window at +1200 ms, run the fit again with `--lock 2=1200`. Use a fresh filename for each output. `--accept-weak` allows low-confidence matches. It cannot move a cue outside the recording or past its neighbor. Invalid input returns 1. Argument errors follow argparse conventions.

- `--window 30000` sets the target duration in milliseconds. A cut inside a continuous conversation can land in the wrong window.
- `--search 8000` checks up to eight seconds on either side. A peak at the limit gets a review flag.
- `--rate 25/24` multiplies timestamps by 25/24 before matching. Use it for a known frame rate conversion.
- `--penalty 0.28` discourages small changes between windows. Lower it for short edits. [This regression test](tests/test_accuracy.py) shows a 40 ms change that disappears with a cost of 0.1.

## How the fit works

1. Join overlapping speakers and split near long pauses. Each cue belongs to exactly one window.
2. Compare the binary subtitle and speech tracks by normalized cross-correlation. An FFT handles the sliding product. Prefix sums handle local variance.
3. For offset `k`, keep the previous score at `k` or switch from the best legal `j` and pay the switch cost. If the gap between groups is `g` frames, the order constraint is `j ≤ k + g`. A running maximum makes each row linear in the number of offsets.
4. Trace back and flag weak peaks. The margin compares a chosen peak with a competitor about 400 ms away or farther. A score of 0.8 means a correlation of 0.8.

The solver caps the score grid at six million entries and each input at 4,320,000 frames. It cannot invent subtitles for new dialogue, identify translations, or drop a scene that has disappeared entirely.

Run `python -m pytest -q` to check exhaustive small paths, noisy inputs, byte boundaries and the saved example. Audio tests need the audio extra and FFmpeg.

## Rebuild the sample on Windows

With the offline Zira voice installed, run these in PowerShell after installing the audio extra.

~~~powershell
.\examples\speak.ps1
python examples/stitch.py speech.local cut.local
cuewarp listen cut.local/cut.wav --decoder ffmpeg -o cut.local/speech.json
cuewarp fit cut.local/train.srt cut.local/speech.json --window 14500 --search 3800 --html cut.local/review.html
~~~

The voice determines line lengths. Other voices can give different matches.

[WebRTC VAD](https://github.com/wiseman/py-webrtcvad) detects speech. [srt](https://github.com/cdown/srt) reads and writes SubRip. [FFmpeg](https://ffmpeg.org/) handles media. [Alignment code](cuewarp) · [Tests](tests)
