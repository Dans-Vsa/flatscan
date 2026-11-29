# flatscan

Turn a phone photo of a document into a flat, top-down scan, entirely offline. Built with Python and OpenCV; no cloud service, model download or API key.

## Features

- [x] Automatic page detection (edge detection with a threshold fallback)
- [x] Perspective correction to an upright page
- [x] Command line interface that never overwrites files unless asked
- [ ] Scan filters (grayscale, black and white, shadow removal)
- [ ] Manual corners and a detection preview
- [ ] Batch mode and multi-page PDF export
- [ ] CI and v1.0.0 release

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

The default output is `<name>_scan.png` next to the photo.

For best results, photograph the page on a background darker than the paper with all four corners visible. Page proportions are estimated from the photographed edge lengths, so shooting from a steep angle can slightly stretch or squash the result.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests draw synthetic photos, so the repository holds no image files.

## Project structure

```
flatscan/
  geometry.py   corner ordering and perspective warp
  detect.py     page outline detection
  cli.py        image I/O and command line
tests/          pytest suite with synthetic photos
```

## License

MIT
