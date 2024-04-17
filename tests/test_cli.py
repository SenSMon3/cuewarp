from cuewarp import cli


def test_missing(tmp_path, capsys):
    missing = tmp_path / "missing.wav"
    assert cli.main(["listen", str(missing), "-o", "out.json"]) == 1
    assert "cuewarp:" in capsys.readouterr().err
