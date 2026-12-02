import numpy as np
import pytest

from flatscan.pdf import write_pdf


def test_pdf_has_one_page_per_image(tmp_path):
    out = tmp_path / "a.pdf"
    write_pdf(out, [np.full((300, 200, 3), 255, np.uint8), np.zeros((100, 100), np.uint8)])
    data = out.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    assert b"/Count 2" in data and data.count(b"/Type /Page ") == 2
    assert b"/DeviceRGB" in data and b"/DeviceGray" in data


def test_xref_offsets_point_at_objects(tmp_path):
    out = tmp_path / "a.pdf"
    write_pdf(out, [np.zeros((50, 50, 3), np.uint8)])
    data = out.read_bytes()
    table = data[data.index(b"xref\n"):].split(b"\n")[3:]
    for number, line in enumerate(table[:5], 1):
        assert data[int(line[:10]):].startswith(b"%d 0 obj" % number)


def test_empty_pdf_is_refused(tmp_path):
    with pytest.raises(ValueError):
        write_pdf(tmp_path / "a.pdf", [])
