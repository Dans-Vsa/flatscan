import numpy as np
import pytest

from flatscan.detect import find_document, trim_edges
from flatscan.geometry import warp
from synthetic import CORNERS, photo


def test_finds_corners_of_a_skewed_sheet():
    np.testing.assert_allclose(find_document(photo()), CORNERS, atol=6)


def test_reports_corners_in_original_pixels_for_large_photos():
    found = find_document(photo(CORNERS * 3, size=(3600, 2700)))
    np.testing.assert_allclose(found, CORNERS * 3, atol=18)


def test_returns_none_without_a_document():
    assert find_document(np.full((600, 400, 3), 40, np.uint8)) is None


def test_ignores_small_rectangles():
    assert find_document(photo(CORNERS * 0.2)) is None


@pytest.mark.parametrize("k", [1, 3])
def test_trimmed_scan_has_no_background_fringe(k):
    image = photo(CORNERS * k, size=(1200 * k, 900 * k))
    page = trim_edges(warp(image, find_document(image)), image.shape[0])
    border = np.concatenate([page[0], page[-1], page[:, 0], page[:, -1]])
    assert border.min() > 200
