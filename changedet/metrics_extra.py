"""Additional ground-truth projection and one-to-one region metrics."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import apply_h


def projection_error(H, H_gt, target_shape, ref_shape):
    if H is None:
        return float("inf")
    h, w = target_shape[:2]
    y, x = np.mgrid[0:h - 1:17j, 0:w - 1:21j]
    points = np.column_stack([x.ravel(), y.ravel()])
    truth = apply_h(H_gt, points)
    visible = ((truth >= 0) & (truth <= np.array(ref_shape[1::-1]) - 1)).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        distances = np.linalg.norm(apply_h(H, points[visible]) - truth[visible], axis=1)
    return float(distances.mean()) if distances.size and np.isfinite(distances).all() else float("inf")


def object_counts(pred, gt, valid, iou_threshold=0.5):
    """Match connected predicted/GT regions one-to-one at IoU >= threshold.

    Regions are mask components, not semantic instances. Touching objects in the
    binary ground truth count as one region. Pixels outside valid are excluded.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("object IoU threshold must be in (0, 1]")
    npred, pl = cv2.connectedComponents((pred & valid).astype(np.uint8), connectivity=8)
    ngt, gl = cv2.connectedComponents((gt & valid).astype(np.uint8), connectivity=8)
    npred -= 1
    ngt -= 1
    if not npred or not ngt:
        return 0, npred, ngt
    joint = np.bincount((pl.ravel().astype(np.int64) * (ngt + 1) + gl.ravel()),
                        minlength=(npred + 1) * (ngt + 1)).reshape(npred + 1, ngt + 1)
    intersection = joint[1:, 1:]
    pa = np.bincount(pl.ravel(), minlength=npred + 1)[1:, None]
    ga = np.bincount(gl.ravel(), minlength=ngt + 1)[None, 1:]
    iou = intersection / np.maximum(pa + ga - intersection, 1)
    # Maximize the number of valid matches before breaking ties by total IoU.
    score = (iou >= iou_threshold) * (min(npred, ngt) + 1) + iou
    rows, cols = linear_sum_assignment(-score)
    tp = int((iou[rows, cols] >= iou_threshold).sum())
    return tp, npred - tp, ngt - tp
