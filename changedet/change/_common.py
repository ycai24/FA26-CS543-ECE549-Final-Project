"""Input validation and fixed-scale grayscale preparation for change maps."""

import cv2
import numpy as np


def prepare(ref, aligned, valid):
    if (ref.dtype != np.uint8 or aligned.dtype != np.uint8 or ref.ndim != 3
            or ref.shape[2] != 3 or aligned.shape != ref.shape):
        raise ValueError("expected equal-shaped RGB uint8 images")
    if valid.shape != ref.shape[:2] or valid.dtype != bool:
        raise ValueError("valid must be a bool mask matching the reference image")
    a = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    b = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Invalid black warp borders must not create artificial filter responses.
    b[~valid] = a[~valid]
    return a, b


def finish(score, valid, radius=0):
    score = np.clip(score, 0, 1).astype(np.float32)
    support = valid
    if radius:
        support = cv2.erode(valid.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)) > 0
    score[~support] = 0
    return score
