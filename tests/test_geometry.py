import itertools

import numpy as np
import pytest

from flatscan.geometry import order_corners, warp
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
