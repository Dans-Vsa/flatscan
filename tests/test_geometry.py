import itertools

import numpy as np
import pytest

from flatscan.geometry import check_corners, order_corners, warp
from synthetic import CORNERS, photo


def test_order_is_independent_of_input_order():
    for permutation in itertools.permutations(range(4)):
        np.testing.assert_array_equal(order_corners(CORNERS[list(permutation)]), CORNERS)


def test_diamond_keeps_four_distinct_corners():
    diamond = [[50, 0], [100, 50], [50, 100], [0, 50]]
    assert len({tuple(p) for p in order_corners(diamond)}) == 4


def test_warp_produces_a_page_filled_with_paper():
    page = warp(photo(), CORNERS)
    assert 570 < page.shape[1] < 600 and 800 < page.shape[0] < 830
    assert page[5:-5, 5:-5].min() > 200


def test_warp_rejects_degenerate_corners():
    with pytest.raises(ValueError):
        warp(photo(), [[10, 10]] * 4)


@pytest.mark.parametrize(
    "points",
    [
        [[0, 0], [100, 0], [100, 100], [900, 100]],  # outside the image
        [[0, 0], [100, 0], [100, 0], [0, 100]],  # repeated point
        [[0, 0], [50, 0], [100, 0], [0, 100]],  # three in a line
        [[0, 0], [200, 0], [60, 60], [0, 200]],  # concave
        [[float("nan"), 0], [100, 0], [100, 100], [0, 100]],
    ],
)
def test_check_corners_rejects_bad_input(points):
    with pytest.raises(ValueError):
        check_corners(points, (300, 400))


def test_check_corners_accepts_the_whole_image_in_any_order():
    ordered = check_corners([[400, 300], [0, 0], [0, 300], [400, 0]], (300, 400))
    np.testing.assert_array_equal(ordered, [[0, 0], [400, 0], [400, 300], [0, 300]])
