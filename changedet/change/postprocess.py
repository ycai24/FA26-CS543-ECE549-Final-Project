"""Optional binary-mask cleanup, scored separately from the raw score-map PR curve."""

import cv2
import numpy as np


def cleanup(mask, valid, min_area=64, opening_size=3, closing_size=5):
    if mask.shape != valid.shape or mask.ndim != 2 or valid.dtype != bool:
        raise ValueError("mask and bool valid must have equal two-dimensional shapes")
    if not isinstance(min_area, int) or min_area < 1:
        raise ValueError("min_area must be a positive integer")
    for size in (opening_size, closing_size):
        if not isinstance(size, int) or size < 1 or size % 2 == 0:
            raise ValueError("morphology sizes must be positive odd integers")
    result = (mask.astype(bool) & valid).astype(np.uint8)
    for operation, size in [(cv2.MORPH_OPEN, opening_size), (cv2.MORPH_CLOSE, closing_size)]:
        if size > 1:
            result = cv2.morphologyEx(result, operation, np.ones((size, size), np.uint8))
            result[~valid] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(result, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels] & valid
