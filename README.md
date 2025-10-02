# Cuewarp

A single offset works until someone cuts a scene. Cuewarp looks for pauses in the subtitles, matches each stretch against speech and keeps the lines in order.

[Save the offline version](docs/index.html) to inspect the three windows locally.

## Try it without a movie

Use Python 3.10 or newer from the repository root.

~~~sh
python -m pip install -e ".[test]"
cuewarp fit examples/train.srt examples/speech.json --window 14500 --search 3800
~~~

The [source](examples/train.srt) has 15 cues. The [output](examples/adjusted.srt) uses three offsets. [map.json](examples/map.json) includes scores and runner-up margins.
