import numpy as np
import pytest

from flatscan import __version__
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


def test_manual_corners_work_when_detection_cannot(tmp_path):
    source, output = tmp_path / "blank.png", tmp_path / "out.png"
    write_image(source, np.zeros((300, 400, 3), np.uint8))
    corners = ["10,10", "210,10", "210,110", "10,110"]
    assert main([str(source), "-o", str(output), "--corners", *corners]) == 0
    assert read_image(output).shape[:2] == (100, 200)


@pytest.mark.parametrize("bad", ["10", "10,20,30", "a,b"])
def test_malformed_corner_is_a_usage_error(bad):
    with pytest.raises(SystemExit) as exit_info:
        main(["a.png", "--corners", bad, "1,1", "2,2", "3,3"])
    assert exit_info.value.code == 2


def test_preview_shows_the_outline_without_touching_the_input(tmp_path):
    source, preview = tmp_path / "a.png", tmp_path / "preview.png"
    write_image(source, photo())
    assert main([str(source), "--preview", str(preview)]) == 0
    drawn = read_image(preview)
    assert drawn.shape == photo().shape and np.any(drawn != photo())
    np.testing.assert_array_equal(read_image(source), photo())


def test_preview_follows_the_overwrite_rules(tmp_path):
    source, output, taken = tmp_path / "a.png", tmp_path / "out.png", tmp_path / "taken.png"
    write_image(source, photo())
    taken.write_bytes(b"keep me")
    for preview in (source, taken, output):
        assert main([str(source), "-o", str(output), "--preview", str(preview)]) == 1
    assert taken.read_bytes() == b"keep me"
    assert not output.exists()
    assert main([str(source), "-o", str(output), "--preview", str(source), "--force"]) == 1


def make_photos(folder, count=3):
    folder.mkdir()
    for index in range(count):
        write_image(folder / f"p{index}.png", photo())
    return folder


def test_folder_input_scans_every_photo_into_the_output_folder(tmp_path, capsys):
    photos = make_photos(tmp_path / "in")
    assert main([str(photos), "-o", str(tmp_path / "out")]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "p0_scan.png", "p1_scan.png", "p2_scan.png"
    ]
    assert "3 scanned, 0 failed" in capsys.readouterr().out


def test_batch_keeps_going_after_a_bad_photo(tmp_path, capsys):
    photos = make_photos(tmp_path / "in", 2)
    (photos / "bad.png").write_text("junk")
    assert main([str(photos), "-o", str(tmp_path / "out")]) == 1
    assert len(list((tmp_path / "out").iterdir())) == 2
    assert "2 scanned, 1 failed" in capsys.readouterr().out


def test_pdf_collects_all_pages(tmp_path):
    photos = make_photos(tmp_path / "in")
    pdf = tmp_path / "all.pdf"
    assert main([str(photos), "-o", str(tmp_path / "out"), "--pdf", str(pdf)]) == 0
    assert b"/Count 3" in pdf.read_bytes()
    assert main([str(photos), "-o", str(tmp_path / "out"), "-f", "--pdf", str(pdf)]) == 0


def test_batch_rejects_corners_and_a_bad_pdf_name(tmp_path):
    photos = make_photos(tmp_path / "in", 2)
    corners = ["1,1", "9,1", "9,9", "1,9"]
    assert main([str(photos), "--corners", *corners]) == 1
    assert main([str(photos), "--pdf", str(tmp_path / "x.txt")]) == 1


def test_empty_folder_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty")]) == 1


def test_rerunning_a_folder_ignores_earlier_scans(tmp_path, capsys):
    photos = make_photos(tmp_path / "in", 2)
    assert main([str(photos)]) == 0
    capsys.readouterr()
    assert main([str(photos), "-f"]) == 0
    assert "2 scanned, 0 failed" in capsys.readouterr().out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"flatscan {__version__}"
