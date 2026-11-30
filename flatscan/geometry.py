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


def check_corners(points, shape):
    """Order hand-picked corners, rejecting any that cannot outline a page in `shape`."""
    quad = order_corners(points)
    height, width = shape[:2]
    if not np.all((quad >= 0) & (quad <= (width, height))):
        raise ValueError(f"corners must be inside the {width}x{height} photo")
    # Convex with four real corners: every turn bends the same (clockwise) way.
    edges = np.roll(quad, -1, axis=0) - quad
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if not np.all(turns > 0):
        raise ValueError("corners must be 4 distinct points forming a convex shape")
    return quad


def draw_outline(image, corners):
    """Return a copy of `image` with the page outline and numbered corners drawn on it."""
    preview = image.copy()
    quad = order_corners(corners).astype(np.int32)
    size = max(1, round(max(image.shape[:2]) / 600))
    cv2.polylines(preview, [quad], True, (0, 200, 0), 2 * size)
    for number, (x, y) in enumerate(quad.tolist(), start=1):
        cv2.circle(preview, (x, y), 5 * size, (0, 0, 255), -1)
        # Offset the label towards the centre so it stays on the photo.
        dx, dy = np.sign(quad.mean(axis=0) - (x, y)).astype(int).tolist()
        spot = (x + dx * 20 * size - 6 * size, y + dy * 20 * size + 6 * size)
        cv2.putText(preview, str(number), spot, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * size,
                    (0, 0, 255), 2 * size)
    return preview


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
