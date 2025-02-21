# Cuewarp

A single offset works until someone cuts a scene. Cuewarp looks for pauses in the subtitles, matches each stretch against speech and keeps the lines in order.

## Try it without a movie

Use Python 3.10 or newer from the repository root.

~~~sh
python -m pip install -e ".[test]"
cuewarp fit examples/train.srt examples/speech.json --window 14500 --search 3800
~~~
