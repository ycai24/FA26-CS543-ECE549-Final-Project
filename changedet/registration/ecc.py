"""Refine a feature homography with ECC, retaining it when refinement is unsafe."""

import cv2
import numpy as np

from ..geometry import apply_h, image_corners, normalize_h, warp_to_ref
from . import cascade


def _gray(image):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("expected nonempty RGB uint8 images of shape H x W x 3")
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def _correlation(a, b, region):
    a = a[region].astype(np.float64)
    b = b[region].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 1e-12 else float("nan")


def refine(ref, tgt, H, iterations=100, epsilon=1e-5, min_overlap=0.25,
           max_corner_shift_px=10.0, min_gain=1e-4):
    """Return (H, diagnostics), always in target-to-reference coordinates.

    ECC uses inv(H), because its warp maps template (reference) to input
    (target). Accept only finite, bounded updates with sufficient coverage and
    increased correlation on the SAME common pixels before and after. These
    image-only checks are safeguards, not proof of ground-truth improvement.
    Input images and the caller's initial H are never modified.
    """
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    if not np.isfinite(min_overlap) or not 0 < min_overlap <= 1:
        raise ValueError("min_overlap must be in (0, 1]")
    if not np.isfinite(max_corner_shift_px) or max_corner_shift_px <= 0:
        raise ValueError("max_corner_shift_px must be positive and finite")
    if not np.isfinite(min_gain) or min_gain < 0:
        raise ValueError("min_gain must be nonnegative and finite")
    gray_ref, gray_tgt = _gray(ref), _gray(tgt)
    info = {"ecc_accepted": False}
    if H is None:
        return None, {**info, "ecc_status": "no_initializer"}
    H = normalize_h(H).copy()
    if not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        raise ValueError("initial homography must be finite and invertible")
    before, foot_before = warp_to_ref(gray_tgt, H, ref.shape)
    if foot_before.sum() < max(25, min_overlap * foot_before.size):
        return H, {**info, "ecc_status": "insufficient_overlap"}
    if not np.isfinite(_correlation(gray_ref, before, foot_before)):
        return H, {**info, "ecc_status": "no_texture"}

    # Pass a copy: OpenCV can update this matrix in place, even on failure.
    initial_inverse = normalize_h(np.linalg.inv(H)).astype(np.float32)
    # Restrict optimization to the initial overlap, away from warp borders.
    # ECC's inputMask is in TARGET coordinates, not the reference coordinates.
    safe_reference = cv2.erode(foot_before.astype(np.uint8), np.ones((11, 11), np.uint8))
    input_mask = cv2.warpPerspective(safe_reference * 255, initial_inverse,
                                     (tgt.shape[1], tgt.shape[0]),
                                     flags=cv2.INTER_NEAREST)
    input_mask = cv2.erode(input_mask, np.ones((5, 5), np.uint8))
    if np.count_nonzero(input_mask) < 25:
        return H, {**info, "ecc_status": "insufficient_overlap"}
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, iterations, epsilon)
    try:
        cc, warp = cv2.findTransformECC(gray_ref, gray_tgt, initial_inverse,
                                        cv2.MOTION_HOMOGRAPHY, criteria, input_mask, 5)
    except cv2.error:
        return H, {**info, "ecc_status": "not_converged"}
    warp = np.asarray(warp, dtype=np.float64)
    if not np.isfinite(cc) or not np.isfinite(warp).all() or np.linalg.matrix_rank(warp) < 3:
        return H, {**info, "ecc_status": "invalid_warp"}
    try:
        candidate = normalize_h(np.linalg.inv(warp))
    except np.linalg.LinAlgError:
        return H, {**info, "ecc_status": "invalid_warp"}
    corners = image_corners(tgt.shape[1], tgt.shape[0])
    homogeneous = np.column_stack([corners, np.ones(4)]) @ candidate.T
    denominators = homogeneous[:, 2]
    if not (np.all(denominators > 1e-8) or np.all(denominators < -1e-8)):
        return H, {**info, "ecc_status": "invalid_warp"}
    with np.errstate(divide="ignore", invalid="ignore"):
        shifts = np.linalg.norm(apply_h(candidate, corners) - apply_h(H, corners), axis=1)
    if not np.isfinite(shifts).all() or shifts.max() > max_corner_shift_px:
        return H, {**info, "ecc_status": "excessive_update"}
    after, foot_after = warp_to_ref(gray_tgt, candidate, ref.shape)
    common = foot_before & foot_after
    info.update(ecc_correlation=float(cc), ecc_corner_shift_px=float(shifts.max()))
    # A refined warp must not improve its score by discarding difficult pixels.
    if foot_after.sum() < 0.95 * foot_before.sum() or common.sum() < max(25, min_overlap * common.size):
        return H, {**info, "ecc_status": "lost_overlap"}
    old_score = _correlation(gray_ref, before, common)
    new_score = _correlation(gray_ref, after, common)
    if not np.isfinite(old_score) or not np.isfinite(new_score):
        return H, {**info, "ecc_status": "no_texture"}
    info.update(ecc_score_before=old_score, ecc_score_after=new_score)
    if new_score <= old_score + min_gain:
        return H, {**info, "ecc_status": "no_improvement"}
    return candidate, {**info, "ecc_accepted": True, "ecc_status": "accepted"}


def register(ref, tgt):
    """Tuned ORB -> SIFT fallback -> guarded ECC refinement."""
    H, info = cascade.register(ref, tgt)
    refined, ecc_info = refine(ref, tgt, H)
    # Feature counts and residuals describe the initializer, not ECC's final fit.
    if "inlier_reprojection_px" in info:
        info["feature_residual_before_ecc_px"] = info.pop("inlier_reprojection_px")
    return refined, {**info, **ecc_info, "method": "cascade_ecc"}
