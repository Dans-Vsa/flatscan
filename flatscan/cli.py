"""Command line entry point."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .detect import find_document, trim_edges
from .filters import FILTERS, apply_filter
from .geometry import check_corners, draw_outline, warp
from .pdf import write_pdf

OUTPUT_TYPES = {".jpg", ".jpeg", ".png"}
INPUT_TYPES = OUTPUT_TYPES | {".bmp", ".webp", ".tif", ".tiff"}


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


def check_target_pdf(path, force):
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"--pdf must end in .pdf: {path}")
    if path.exists() and not force:
        raise ValueError(f"{path} exists, use --force to overwrite")


def collect_inputs(paths):
    """Expand folders into their images (sorted by name); keep plain files as given."""
    found = []
    for path in paths:
        if path.is_dir():
            images = sorted(p for p in path.iterdir() if p.suffix.lower() in INPUT_TYPES and not p.stem.endswith("_scan"))
            if not images:
                raise ValueError(f"no images in folder: {path}")
            found += images
        else:
            found.append(path)
    return found


def scan_one(source, output, args):
    """Scan one photo, write it to output, and return the finished page."""
    image = read_image(source)
    check_target(output, source, args.force)
    if args.preview:
        check_target(args.preview, source, args.force)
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
    page = warp(image, corners)
    if not args.corners:
        page = trim_edges(page, image.shape[0])
    page = apply_filter(page, args.filter)
    write_image(output, page)
    if args.preview:
        write_image(args.preview, draw_outline(image, corners))
        print(f"saved preview {args.preview}")
    print(f"saved {output} ({page.shape[1]}x{page.shape[0]})")
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="flatscan", description="Turn photos of documents into flat scans."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("input", type=Path, nargs="+", help="photo(s) or folder(s) of photos")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="single photo: output file (default <input>_scan.png); "
        "several photos: output folder (default: next to each photo)",
    )
    parser.add_argument("-f", "--force", action="store_true", help="overwrite the output file")
    parser.add_argument(
        "--filter", choices=FILTERS, default="color", help="scan look (default: color)"
    )
    parser.add_argument(
        "--corners",
        nargs=4,
        type=parse_point,
        metavar="X,Y",
        help="page corners in photo pixels, any order; skips detection (one photo only)",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        help="also save the photo with the page outline drawn on it (one photo only)",
    )
    parser.add_argument("--pdf", type=Path, help="also bundle all scanned pages into one PDF")
    args = parser.parse_args(argv)

    try:
        sources = collect_inputs(args.input)
        batch = len(sources) > 1
        if batch and (args.corners or args.preview):
            raise ValueError("--corners and --preview work with a single photo only")
        if args.pdf:
            check_target_pdf(args.pdf, args.force)
        if batch and args.output:
            args.output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as error:
        print(f"flatscan: {error}", file=sys.stderr)
        return 1

    pages, failed = [], 0
    for source in sources:
        if batch:
            folder = args.output or source.parent
            output = folder / f"{source.stem}_scan.png"
        else:
            output = args.output or source.with_name(f"{source.stem}_scan.png")
        try:
            pages.append(scan_one(source, output, args))
        except (OSError, ValueError) as error:
            print(f"flatscan: {source}: {error}" if batch else f"flatscan: {error}", file=sys.stderr)
            failed += 1

    if args.pdf and pages:
        try:
            write_pdf(args.pdf, pages)
            print(f"saved {args.pdf} ({len(pages)} pages)")
        except (OSError, ValueError) as error:
            print(f"flatscan: {error}", file=sys.stderr)
            failed += 1
    if batch:
        print(f"{len(pages)} scanned, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
