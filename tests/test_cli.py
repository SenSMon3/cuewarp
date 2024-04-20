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
