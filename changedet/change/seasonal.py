"""Experimental SSIM cleanup for already-aligned outdoor image pairs.

Optional HSV vegetation suppression is a scene assumption: vegetation changes
are treated as nuisance. It can hide genuine changes and is off by default.
Settings were explored on a real test example, not validated on development
images; this module does not replace the frozen benchmark detector/settings.
"""
import cv2
import numpy as np

from .ssim import change_map
from .postprocess import cleanup


def refine(ref, aligned, valid, threshold=0.4, suppress_vegetation=False,
           vegetation_dilation=5, min_area=256, opening_size=5, closing_size=11):
    """Return cleaned mask, original SSIM score, and candidate vegetation mask.

    Inputs must already share reference coordinates. No registration is
    performed here. No ground truth, foreground position, or label mask is used.
    HSV limits are OpenCV H=30..95, S>=45, V>=30 (uint8 units).
    """
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('threshold must be in (0, 1]')
    if not isinstance(vegetation_dilation, int) or vegetation_dilation < 1 or vegetation_dilation % 2 == 0:
        raise ValueError('vegetation_dilation must be a positive odd integer')
    score = change_map(ref, aligned, valid)
    vegetation = np.zeros(valid.shape, np.uint8)
    if suppress_vegetation:
        for image in (ref, aligned):
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            vegetation |= ((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 95)
                           & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 30)
                           & valid).astype(np.uint8)
        vegetation = cv2.dilate(vegetation, np.ones((vegetation_dilation, vegetation_dilation), np.uint8))
    vegetation = vegetation.astype(bool) & valid
    candidates = (score >= threshold) & valid & ~vegetation
    mask = cleanup(candidates, valid, min_area=min_area,
                   opening_size=opening_size, closing_size=closing_size)
    return mask, score, vegetation
