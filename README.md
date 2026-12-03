# flatscan

[![CI](https://github.com/Dans-Vsa/flatscan/actions/workflows/ci.yml/badge.svg)](https://github.com/Dans-Vsa/flatscan/actions/workflows/ci.yml)

Turn a phone photo of a document into a flat, top-down scan, entirely offline. Built with Python and OpenCV; no cloud service, model download or API key.

## Features

- [x] Automatic page detection (edge detection with a threshold fallback)
- [x] Perspective correction to an upright page
- [x] Command line interface that never overwrites files unless asked
- [x] Scan filters (grayscale, black and white, shadow removal)
- [x] Manual corners and a detection preview
- [x] Batch mode (several photos or whole folders) and multi-page PDF export
- [x] CI on Linux and Windows, v1.0.0 release (see [CHANGELOG](CHANGELOG.md))

## Tech stack

Python 3.10+, OpenCV (headless), NumPy, pytest.

## Setup

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On macOS / Linux, create the environment with `python3 -m venv .venv` and use `.venv/bin/` instead of `.\.venv\Scripts\`.

## Usage

```powershell
.\.venv\Scripts\flatscan.exe photo.jpg
.\.venv\Scripts\flatscan.exe photo.jpg -o page.png --force
```

The default output is `<name>_scan.png` next to the photo. `flatscan --version` prints the installed version.

### Filters

```powershell
.\.venv\Scripts\flatscan.exe photo.jpg --filter bw
```

| `--filter` | Result |
|------------|--------|
| `color` (default) | the flattened page as photographed |
| `clean` | colour, with shadows and uneven lighting removed |
| `gray` | plain grayscale |
| `bw` | shadows removed, then pure black and white |

`clean` and `bw` are meant for text pages; large solid dark areas such as photos get washed out.

### Preview and manual corners

```powershell
.\.venv\Scripts\flatscan.exe photo.jpg --preview outline.png
```

If the detected outline is wrong, or no page is found, give the four corners as `X,Y` pixel positions in any order:

```powershell
.\.venv\Scripts\flatscan.exe photo.jpg --corners "180,140" "760,190" "720,1010" "130,940"
```

Keep the quotes: PowerShell otherwise splits `180,140` into two arguments.

### Batch mode and PDF

Pass several photos and/or folders. Folders are scanned in name order (files ending in `_scan` are skipped, so re-running is safe). With several photos, `-o` is an output folder, created if needed.

```powershell
.\.venv\Scripts\flatscan.exe pages\ -o scans --filter bw --pdf scans\document.pdf
```

A bad photo is reported and skipped; the rest are still scanned and the exit code is 1. `--pdf` bundles every page that succeeded into one PDF (one page per photo, built without extra dependencies). `--corners` and `--preview` work with a single photo only.

Auto-detected scans are trimmed by a few pixels on each side to remove background fringe.

For best results, photograph the page on a background darker than the paper with all four corners visible. Page proportions are estimated from the photographed edge lengths, so shooting from a steep angle can slightly stretch or squash the result.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests draw synthetic photos, so the repository holds no image files.

## Project structure

```
flatscan/
  geometry.py   corner ordering and checks, preview drawing, perspective warp
  detect.py     page outline detection
  filters.py    scan filters and shadow removal
  pdf.py        minimal multi-page PDF writer
  cli.py        image I/O, batch handling and command line
tests/          pytest suite with synthetic photos
```

## License

MIT
