import pytest
from cuewarp import Cue


def test_move():
    assert Cue(100, 201, "hey").moved(-100) == Cue(0, 101, "hey")
    with pytest.raises(ValueError):
        Cue(10, 20, "oh").moved(-11)
    with pytest.raises(TypeError):
        Cue(0, 12.4, "oops")
