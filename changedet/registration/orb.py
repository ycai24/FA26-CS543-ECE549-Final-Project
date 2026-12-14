"""ORB + nearest-neighbor ratio test + RANSAC baseline."""

import cv2

from ._features import register_features


def register(ref, tgt, ratio=0.75, ransac_px=3.0, nfeatures=3000):
    """Return (target-to-reference H or None, scalar diagnostics).

    Inputs are RGB uint8. ORB's default WTA_K=2 uses Hamming distance.
    ransac_px is the reprojection threshold in reference-image pixels.
    """
    return register_features(
        ref,
        tgt,
        cv2.ORB_create(nfeatures=nfeatures),
        cv2.NORM_HAMMING,
        "orb_ransac",
        ratio,
        ransac_px,
    )


def register_tuned(ref, tgt):
    """Frozen PolyHaven50 Step 6 choice. Keep register() as the original baseline."""
    H, info = register(ref, tgt, ratio=0.70, ransac_px=5.0, nfeatures=5000)
    info["method"] = "orb_tuned_ransac"
    return H, info
