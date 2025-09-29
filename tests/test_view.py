import json
from pathlib import Path

from cuewarp.cli import main


def test_private_text(tmp_path):
    base = Path(__file__).resolve().parents[1] / "examples"
    source = tmp_path / "captions.srt"
    source.write_text(
        (base / "train.srt").read_text("utf-8").replace("I did.", "secret</script>"), "utf-8"
    )
    dest = tmp_path / "report.html"
    assert (
        main(
            [
                "fit",
                str(source),
                str(base / "speech.json"),
                "--window",
                "14500",
                "--search",
                "3800",
                "--html",
                str(dest),
            ]
        )
        == 0
    )
    html = dest.read_text("utf-8")
    assert "secret" not in html and "paper" not in html
    data = json.loads(html.split('id="sample">')[1].split("</script>")[0])
    assert data["summary"]["changes"] == 2
