"""Find the outline of a sheet of paper in a photo."""

import math

import cv2
import numpy as np

from .geometry import order_corners

WORK_HEIGHT = 800
MIN_AREA_RATIO = 0.15


def _binary_maps(gray):
    """Candidate binary images: edges first, then a global threshold fallback."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Close (not dilate) bridges small gaps without pushing the outline into the background.
    yield cv2.morphologyEx(cv2.Canny(blurred, 50, 150), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    yield cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def trim_edges(page, photo_height):
    """Cut the thin background fringe left around a page warped from detected corners."""
    # Detected corners are only accurate to about one pixel of the downscaled work image.
    margin = math.ceil(max(1.0, photo_height / WORK_HEIGHT)) + 1
    return page[margin:-margin, margin:-margin]


def find_document(image):
    """Return the 4 ordered corners (in input pixels) of the document, or None."""
    scale = min(1.0, WORK_HEIGHT / image.shape[0])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    min_area = MIN_AREA_RATIO * gray.size

    for binary in _binary_maps(gray):
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(contour) < min_area:
                break
            quad = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            # The frame of the photo itself is not a document.
            if cv2.contourArea(quad) > 0.98 * gray.size:
                continue
            return order_corners(quad.reshape(4, 2) / scale)
    return None
