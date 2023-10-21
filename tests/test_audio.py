import pytest
from cuewarp import audio


@pytest.mark.parametrize("ms", [10, 20, 30])
def test_byte_boundaries(ms):
    raw = bytes(range(256)) * 5
    blocks = list(audio.frames([raw[i : i + 7] for i in range(0, len(raw), 7)], ms))
    assert all(len(f) == ms * 32 for f in blocks)
    assert b"".join(blocks)[: len(raw)] == raw
    with pytest.raises(ValueError, match="byte"):
        list(audio.frames([b"a"], ms))


def test_filter():
    assert audio.smooth([0, 1, 0, 0, 1, 1, 0, 1, 1], 1).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert audio.smooth([0, 1, 0], 0).tolist() == [0, 1, 0]
