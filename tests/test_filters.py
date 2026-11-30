import numpy as np
import pytest

from flatscan.filters import apply_filter


def shaded_page():
    """White paper with lighting falling off left to right, plus two ink strokes."""
    light = np.linspace(1.0, 0.4, 600)
    page = np.repeat((235 * light)[None, :], 400, axis=0)
    page[100:106, 50:150] *= 0.2
    page[300:306, 450:550] *= 0.2
    return np.dstack([page.astype(np.uint8)] * 3)


@pytest.mark.parametrize("name", ["clean", "bw"])
def test_shadow_is_removed_and_ink_survives(name):
    out = apply_filter(shaded_page(), name)
    assert out[200, 20:580].min() > 240  # blank paper is white on both sides
    assert out[103, 100].max() < 100 and out[303, 500].max() < 100


def test_bw_is_strictly_two_tone():
    assert set(np.unique(apply_filter(shaded_page(), "bw"))) == {0, 255}


def test_gray_and_color_keep_the_lighting():
    page = shaded_page()
    assert apply_filter(page, "color") is page
    assert apply_filter(page, "gray").shape == (400, 600)


def test_unknown_filter_is_rejected():
    with pytest.raises(ValueError):
        apply_filter(shaded_page(), "sepia")
