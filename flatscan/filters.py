"""Clean up a flattened page so it reads like a scan."""

import cv2
import numpy as np

FILTERS = ("color", "clean", "gray", "bw")
BACKGROUND_SIZE = 600


def remove_shadow(image):
    """Even out lighting by dividing the image by an estimate of the bare paper."""
    # shortcut: solid dark areas wider than the text (photos, filled boxes) get washed
    # out; mask them before estimating the background if such pages matter.
    height, width = image.shape[:2]
    scale = min(1.0, BACKGROUND_SIZE / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Dilation erases dark ink; the median blur smooths what is left.
    background = cv2.medianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), 21)
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(image, background, scale=255)


def apply_filter(image, name):
    """Return `image` (BGR) processed with one of FILTERS."""
    if name == "color":
        return image
    if name == "gray":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if name == "clean":
        return remove_shadow(image)
    if name == "bw":
        gray = remove_shadow(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        # A fixed cut works because the paper is already normalised to white; Otsu
        # would split paper noise in two on a nearly blank page.
        return cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)[1]
    raise ValueError(f"unknown filter: {name}")
