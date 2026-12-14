"""SIFT + nearest-neighbor ratio test + RANSAC baseline."""

import cv2

from ._features import register_features


def register(ref, tgt, ratio=0.75, ransac_px=3.0, nfeatures=0):
    """Return (target-to-reference H or None, scalar diagnostics).

    Inputs are RGB uint8. nfeatures=0 keeps all SIFT features.
    ransac_px is the reprojection threshold in reference-image pixels.
    """
    return register_features(
        ref,
        tgt,
        cv2.SIFT_create(nfeatures=nfeatures),
        cv2.NORM_L2,
        "sift_ransac",
        ratio,
        ransac_px,
    )
