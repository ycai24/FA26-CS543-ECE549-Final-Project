"""Shared matching and homography estimation for feature baselines."""

import cv2
import numpy as np

from ..geometry import normalize_h


def register_features(ref, tgt, detector, norm, method, ratio, ransac_px):
    if not 0 < ratio < 1 or not np.isfinite(ransac_px) or ransac_px <= 0:
        raise ValueError("ratio must be in (0, 1) and ransac_px must be positive")
    # Reject invalid caller inputs; expected registration failures return None.
    for image in (ref, tgt):
        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
        ):
            raise ValueError("expected nonempty RGB uint8 images of shape H x W x 3")
    info = dict(
        method=method,
        kp_ref=0,
        kp_tgt=0,
        matches=0,
        inliers=0,
        inlier_ratio=0.0,
        status="insufficient_features",
    )
    # A line cannot constrain a homography. ORB's pyramid may also collapse.
    if min(*ref.shape[:2], *tgt.shape[:2]) < 2:
        return None, info

    kr, dr = detector.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), None)
    kt, dt = detector.detectAndCompute(cv2.cvtColor(tgt, cv2.COLOR_RGB2GRAY), None)
    info.update(kp_ref=len(kr), kp_tgt=len(kt))
    if dr is None or dt is None or len(kr) < 4 or len(kt) < 4:
        return None, info
    neighbors = cv2.BFMatcher(norm).knnMatch(dt, dr, k=2)
    return fit_matches(kr, kt, neighbors, info, ratio, ransac_px)


def fit_matches(kr, kt, neighbors, info, ratio, ransac_px):
    """Fit one setting, allowing a grid search to reuse the same KNN matches."""
    info = info.copy()
    # Ignore ambiguous descriptors using Lowe's nearest/second-nearest ratio.
    good = []
    for pair in neighbors:
        if len(pair) == 2:
            best, second = pair
            if best.distance < ratio * second.distance:
                good.append(best)
    info["matches"] = len(good)
    if len(good) < 4:
        info["status"] = "insufficient_matches"
        return None, info
    src = np.float32([kt[m.queryIdx].pt for m in good])
    dst = np.float32([kr[m.trainIdx].pt for m in good])
    # Query points belong to target: H must map target -> reference.
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if mask is not None:
        info["inliers"] = int(mask.sum())
        info["inlier_ratio"] = info["inliers"] / len(good)
    if (
        H is None
        or not np.isfinite(H).all()
        or np.linalg.matrix_rank(H) < 3
        or info["inliers"] < 4
    ):
        info["status"] = "homography_failed"
        return None, info
    H = normalize_h(H)
    # This is a fitted inlier residual, not a ground-truth accuracy metric.
    selected = mask.ravel().astype(bool)
    projected = cv2.perspectiveTransform(src[selected, None, :], H)[:, 0, :]
    info["inlier_reprojection_px"] = float(
        np.linalg.norm(projected - dst[selected], axis=1).mean()
    )
    info["status"] = "ok"
    return H, info
