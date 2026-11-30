"""Command line entry point."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .detect import find_document
from .filters import FILTERS, apply_filter
from .geometry import check_corners, draw_outline, warp

OUTPUT_TYPES = {".jpg", ".jpeg", ".png"}


def read_image(path):
    # np.fromfile + imdecode, because cv2.imread fails on non-ASCII Windows paths.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"not a readable image: {path}")
    return image


def write_image(path, image):
    ok, encoded = cv2.imencode(path.suffix.lower(), image)
    if not ok:
        raise ValueError(f"could not encode: {path}")
    path.write_bytes(encoded.tobytes())


def parse_point(text):
    try:
        x, y = (float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y but got {text!r}") from None
    return x, y


def check_target(path, source, force):
    """Refuse output paths that are the wrong type or would destroy a file."""
    if path.suffix.lower() not in OUTPUT_TYPES:
        raise ValueError(f"output must end in .png or .jpg: {path}")
    if path.exists() and path.samefile(source):
        raise ValueError("refusing to overwrite the input photo")
    if path.exists() and not force:
        raise ValueError(f"{path} exists, use --force to overwrite")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="flatscan", description="Turn a photo of a document into a flat scan."
    )
    parser.add_argument("input", type=Path, help="photo of the document")
    parser.add_argument("-o", "--output", type=Path, help="default: <input>_scan.png")
    parser.add_argument("-f", "--force", action="store_true", help="overwrite the output file")
    parser.add_argument(
        "--filter", choices=FILTERS, default="color", help="scan look (default: color)"
    )
    parser.add_argument(
        "--corners",
        nargs=4,
        type=parse_point,
        metavar="X,Y",
        help="page corners in photo pixels, any order; skips detection",
    )
    parser.add_argument(
        "--preview", type=Path, help="also save the photo with the page outline drawn on it"
    )
    args = parser.parse_args(argv)
    output = args.output or args.input.with_name(f"{args.input.stem}_scan.png")

    try:
        image = read_image(args.input)
        check_target(output, args.input, args.force)
        if args.preview:
            check_target(args.preview, args.input, args.force)
            if args.preview.resolve() == output.resolve():
                raise ValueError("--preview and the scan need different files")
        if args.corners:
            corners = check_corners(args.corners, image.shape)
        else:
            corners = find_document(image)
        if corners is None:
            raise ValueError(
                "no document found; use a darker background and show all 4 corners, or --corners"
            )
        page = apply_filter(warp(image, corners), args.filter)
        write_image(output, page)
        if args.preview:
            write_image(args.preview, draw_outline(image, corners))
    except (OSError, ValueError) as error:
        print(f"flatscan: {error}", file=sys.stderr)
        return 1

    if args.preview:
        print(f"saved preview {args.preview}")
    print(f"saved {output} ({page.shape[1]}x{page.shape[0]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
