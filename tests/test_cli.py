import pytest
from cuewarp import cli


def test_missing(tmp_path, capsys):
    missing = tmp_path / "missing.wav"
    assert cli.main(["listen", str(missing), "-o", "out.json"]) == 1
    assert "cuewarp:" in capsys.readouterr().err


def test_rates():
    from argparse import ArgumentTypeError

    assert cli.clock("25/24") == (25, 24)
    for bad in ["0", "12/0", "a", "0.1"]:
        with pytest.raises(ArgumentTypeError):
            cli.clock(bad)


@pytest.fixture
def sample(tmp_path):
    source, mask = tmp_path / "orig.srt", tmp_path / "trace.json"
    source.write_text("1\n00:00:01,000 --> 00:00:01,600\nHello\n\n", "utf-8")
    bits = [0] * 70 + [1] * 30 + [0] * 50
    mask.write_text(cli.record.encode(cli.record.trace(bits, 20)), "utf-8")
    return ["fit", str(source), str(mask)]


def test_preview(sample, tmp_path, capsys):
    assert cli.main(sample) == 0
    info = cli.json.loads(capsys.readouterr().out)
    assert info["windows"][0]["offset_ms"] == 400
    assert len(list(tmp_path.iterdir())) == 2


def test_locks():
    assert cli.parse_locks(["4=-460"]) == {3: -460}
    for bad in [["0=3"], ["1=4", "1=4"], ["3=4=9"]]:
        with pytest.raises(ValueError):
            cli.parse_locks(bad)


def test_write_srt(sample, tmp_path):
    output = tmp_path / "adjusted.srt"
    args = sample + ["-o", str(output)]
    assert cli.main(args) == 0
    assert "00:00:01,400" in output.read_text()
    assert cli.main(args) == 1


def test_recovery(sample, tmp_path):
    mask, dest = tmp_path / "trace.json", tmp_path / "out.srt"
    mask.write_text(cli.record.encode(cli.record.trace([0] * 150, 20)), "utf-8")
    args = sample + ["-o", str(dest)]
    assert cli.main(args) == 2 and not dest.exists()
    assert cli.main(args + ["--lock", "1=200"]) == 0
    assert "00:00:01,200" in dest.read_text()


def test_short(sample, tmp_path):
    (tmp_path / "trace.json").write_text(cli.record.encode(cli.record.trace([1], 20)), "utf-8")
    assert cli.main(sample + ["--accept-weak"]) == 1
