"""Optional illumination preprocessing; transforms appearance without moving pixels."""

import cv2
import numpy as np


def gamma_match(ref, tgt):
    for image in (ref, tgt):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("expected nonempty RGB uint8 images")
    a = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).mean() / 255
    b = cv2.cvtColor(tgt, cv2.COLOR_RGB2GRAY).mean() / 255
    gamma = float(np.clip(np.log(a) / np.log(b), 0.5, 2.0)) if 0.01 < a < 0.99 and 0.01 < b < 0.99 else 1.0
    lut = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    return ref.copy(), cv2.LUT(tgt, lut)


def clahe_gamma(ref, tgt):
    ref, tgt = gamma_match(ref, tgt)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # Apply equalization to luminance, preserving original chroma for display.
    def apply(image):
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return apply(ref), apply(tgt)
