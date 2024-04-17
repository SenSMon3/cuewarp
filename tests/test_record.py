import pytest
from cuewarp import record


def test_edges():
    assert record.trace([1, 1, 0, 1], 10)["speech"] == [[0, 2], [3, 4]]
    assert record.ranges([0, 0, 0]) == []


def test_validation():
    raw = record.trace([1, 0, 1], 20)
    assert record.restore(raw)[0].tolist() == [1, 0, 1]
    for change in (
        {"frames": 10**18},
        {"speech": [[0, 3], [2, 3]]},
        {"speech": [[-1, 2]]},
        {"speech": [[False, 1]]},
        {"tick_ms": 12},
        {"format": "old"},
    ):
        with pytest.raises(ValueError):
            record.restore(raw | change)


def test_nonfinite():
    with pytest.raises(ValueError):
        record.encode({"number": float("nan")})


def test_report():
    from cuewarp import Cue
    from cuewarp.align import Config, align

    config = Config()
    item = Cue(0, 20, "private words")
    info = record.report(align([item], [1, 0], config), config, {0: 0}, (1, 1))
    assert "private words" not in record.encode(info)
    assert info["windows"][0]["locked"]


def test_paths(tmp_path):
    dest = tmp_path / "first"
    existing = tmp_path / "other"
    existing.write_bytes(b"text")
    with pytest.raises(FileExistsError):
        record.write_new([(dest, "start"), (existing, "end")])
    assert not dest.exists()
    with pytest.raises(ValueError):
        record.write_new([(dest, "start"), (dest, "end")])
    record.write_new([(dest, "a\nb\n")])
    assert dest.read_bytes() == b"a\nb\n" and existing.read_bytes() == b"text"
