"""Unsigned gradient-orientation differences, with explicit flat/edge handling."""

import cv2
import numpy as np

from ._common import finish, prepare


def change_map(ref, aligned, valid):
    a, b = prepare(ref, aligned, valid)
    gradients = []
    for gray in (a, b):
        gray = cv2.GaussianBlur(gray, (3, 3), 0.8)
        x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
        y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
        gradients.append((x, y, np.hypot(x, y)))
    x1, y1, mag1 = gradients[0]
    x2, y2, mag2 = gradients[1]
    edge1, edge2 = mag1 > 0.02, mag2 > 0.02
    both = edge1 & edge2
    score = np.zeros(a.shape, np.float32)
    cosine = np.abs(x1 * x2 + y1 * y2) / np.maximum(mag1 * mag2, 1e-12)
    # Roundoff in float32 dot products must not turn identical gradients into
    # artificial changes that an automatic threshold could amplify.
    cosine[cosine > 1 - 1e-6] = 1
    score[both] = np.arccos(np.clip(cosine[both], 0, 1)) / (np.pi / 2)
    # An edge appearing/disappearing is also evidence of change. Flat/flat = 0.
    score[edge1 ^ edge2] = 1
    return finish(score, valid, radius=2)
