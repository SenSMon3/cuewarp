import pytest
from cuewarp import Cue


def test_move():
    assert Cue(100, 201, "hey").moved(-100) == Cue(0, 101, "hey")
    with pytest.raises(ValueError):
        Cue(10, 20, "oh").moved(-11)
    with pytest.raises(TypeError):
        Cue(0, 12.4, "oops")


def test_track_order():
    from cuewarp.track import validate

    a, b = Cue(10, 80, "A"), Cue(20, 40, "B")
    validate([a, b])
    for invalid in ([], [b, a]):
        with pytest.raises(ValueError):
            validate(invalid)


SAMPLE = "\ufeff8\r\n00:00:00,108 --> 00:00:01,999 X1:12\r\n<i>Hi</i>\r\nBye\r\n\r\n"


def test_bom():
    from cuewarp.track import loads

    assert loads(SAMPLE) == [Cue(108, 1999, "<i>Hi</i>\nBye", "X1:12")]
    with pytest.raises(ValueError):
        loads("bad subtitle")


def test_round_trip():
    from cuewarp.track import dumps, loads

    cues = loads(SAMPLE)
    assert loads(dumps(cues)) == cues
    assert dumps(cues).startswith("1\n")


def test_islands():
    from cuewarp.track import islands

    entries = [(0, 90), (20, 60), (80, 100), (100, 120), (121, 133)]
    assert islands([Cue(a, b, "_") for a, b in entries]) == [(0, 4), (4, 5)]


def test_rate():
    from cuewarp.track import rescale

    assert rescale([Cue(12, 24000, "s")], 25, 24) == [Cue(13, 25000, "s")]
    with pytest.raises(ValueError):
        rescale([], -1, 1)


def test_raster():
    from cuewarp.track import activity

    spans = [Cue(1, 40, "x"), Cue(10, 30, "y"), Cue(65, 70, "z")]
    assert activity(spans, 20).tolist() == [1, 1, 0, 1]
    with pytest.raises(ValueError, match="exceeds"):
        activity(spans, 20, limit=3)
