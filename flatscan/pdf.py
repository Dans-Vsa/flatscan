"""Minimal multi-page PDF writer: one JPEG image per page, no extra dependencies."""

import cv2

DPI = 150  # pixels per inch assumed when sizing pages


def write_pdf(path, pages, quality=90):
    """Save BGR/gray images as a PDF, one page each, sized to the image."""
    if not pages:
        raise ValueError("no pages to put in the PDF")
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", None]  # 2 = page tree, filled in below
    kids = []
    for page in pages:
        ok, jpeg = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("could not encode a page for the PDF")
        height, width = page.shape[:2]
        space = b"/DeviceGray" if page.ndim == 2 else b"/DeviceRGB"
        w, h = width * 72 / DPI, height * 72 / DPI
        base = len(objects) + 1  # numbers of the page, image and content objects
        kids.append(f"{base} 0 R")
        content = f"q {w:.2f} 0 0 {h:.2f} 0 0 cm /Im Do Q".encode()
        objects += [
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.2f} {h:.2f}] "
            f"/Resources << /XObject << /Im {base + 1} 0 R >> >> /Contents {base + 2} 0 R >>".encode(),
            b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s "
            b"/BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n"
            % (width, height, space, len(jpeg)) + jpeg.tobytes() + b"\nendstream",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        ]
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
