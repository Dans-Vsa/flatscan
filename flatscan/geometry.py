"""Corner ordering and perspective correction."""

import cv2
import numpy as np


def order_corners(points):
    """Return 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    # Sort clockwise around the centre (image y grows downwards), then start at the
    # point nearest the origin. Unlike the sum/difference trick, never repeats a point.
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def warp(image, corners):
    """Map the quadrilateral given by `corners` onto an upright rectangle."""
    quad = order_corners(corners)
    # shortcut: page size comes from the longest edges, so steep angles skew the aspect
    # ratio; estimate the camera focal length if exact proportions are ever needed.
    tl, tr, br, bl = quad
    width = int(round(float(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))))
    height = int(round(float(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))))
    if width < 2 or height < 2:
        raise ValueError("corners do not enclose a usable area")
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(quad, target)
    return cv2.warpPerspective(image, matrix, (width, height))
