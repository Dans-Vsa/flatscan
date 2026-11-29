import numpy as np

from flatscan.detect import find_document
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
