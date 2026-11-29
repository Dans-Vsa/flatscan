"""Draw fake document photos so tests need no binary fixtures."""

import cv2
import numpy as np

CORNERS = np.float32([[180, 140], [760, 190], [720, 1010], [130, 940]])


def photo(corners=CORNERS, size=(1200, 900)):
    image = np.full((*size, 3), 40, np.uint8)
    cv2.fillConvexPoly(image, corners.astype(np.int32), (235, 235, 235))
    return image
