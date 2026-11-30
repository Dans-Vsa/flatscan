import numpy as np

from flatscan.cli import main, read_image, write_image
from synthetic import photo


def test_scans_a_photo_with_a_non_ascii_name(tmp_path):
    source = tmp_path / "résumé.png"
    write_image(source, photo())
    assert main([str(source)]) == 0
    assert read_image(tmp_path / "résumé_scan.png").mean() > 200


def test_does_not_overwrite_without_force(tmp_path):
    source, output = tmp_path / "a.png", tmp_path / "out.png"
    write_image(source, photo())
    output.write_bytes(b"keep me")
    assert main([str(source), "-o", str(output)]) == 1
    assert output.read_bytes() == b"keep me"
    assert main([str(source), "-o", str(output), "--force"]) == 0


def test_never_overwrites_the_input(tmp_path):
    source = tmp_path / "a.png"
    write_image(source, photo())
    before = source.read_bytes()
    assert main([str(source), "-o", str(source), "--force"]) == 1
    assert source.read_bytes() == before


def test_reports_errors_without_a_traceback(tmp_path, capsys):
    blank, junk = tmp_path / "blank.png", tmp_path / "junk.png"
    write_image(blank, np.zeros((300, 300, 3), np.uint8))
    junk.write_text("not an image")
    for source in (blank, junk, tmp_path / "missing.png"):
        assert main([str(source)]) == 1
    assert main([str(blank), "-o", str(tmp_path / "x.gif")]) == 1
    assert "Traceback" not in capsys.readouterr().err


def test_filter_option_changes_the_output(tmp_path):
    source, output = tmp_path / "a.png", tmp_path / "bw.png"
    write_image(source, photo())
    assert main([str(source), "-o", str(output), "--filter", "bw"]) == 0
    assert set(np.unique(read_image(output))) <= {0, 255}
