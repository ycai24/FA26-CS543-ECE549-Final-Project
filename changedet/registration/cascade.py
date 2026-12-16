"""Try tuned ORB first, then SIFT if geometric support is weak."""

import numpy as np

from . import orb, sift


def _support_reason(H, info, min_inliers, min_inlier_ratio, max_residual_px):
    if H is None:
        return info.get("status", "no_model")
    if info.get("inliers", 0) < min_inliers:
        return "too_few_inliers"
    if info.get("inlier_ratio", 0) < min_inlier_ratio:
        return "low_inlier_ratio"
    if not np.isfinite(info.get("inlier_reprojection_px", np.inf)):
        return "invalid_residual"
    if info["inlier_reprojection_px"] > max_residual_px:
        return "large_residual"
    return "ok"


def register(ref, tgt, min_inliers=20, min_inlier_ratio=0.25, max_residual_px=3.0):
    """Return target-to-reference H and scalar diagnostics; no ground truth used.

    Thresholds are starting settings, not benchmark-tuned results. If neither
    initializer meets all support gates, return None rather than a weak model.
    The residual is fitted feature error, not ground-truth alignment accuracy.
    """
    if not isinstance(min_inliers, int) or min_inliers < 4:
        raise ValueError("min_inliers must be an integer of at least four")
    if not np.isfinite(min_inlier_ratio) or not 0 <= min_inlier_ratio <= 1:
        raise ValueError("min_inlier_ratio must be between zero and one")
    if not np.isfinite(max_residual_px) or max_residual_px <= 0:
        raise ValueError("max_residual_px must be positive and finite")

    H_orb, orb_info = orb.register_tuned(ref, tgt)
    reason = _support_reason(H_orb, orb_info, min_inliers, min_inlier_ratio, max_residual_px)
    diagnostics = {"orb_" + k: v for k, v in orb_info.items()}
    diagnostics["fallback_reason"] = reason
    if reason == "ok":
        return H_orb, {**orb_info, **diagnostics, "method": "cascade", "branch": "orb"}

    H_sift, sift_info = sift.register(ref, tgt)
    sift_reason = _support_reason(H_sift, sift_info, min_inliers, min_inlier_ratio, max_residual_px)
    diagnostics.update({"sift_" + k: v for k, v in sift_info.items()})
    info = {**sift_info, **diagnostics, "method": "cascade", "branch": "sift"}
    if sift_reason == "ok":
        return H_sift, info
    info.update(status="insufficient_support", branch="failed", sift_rejection=sift_reason)
    return None, info
