"""ECC direction, real refinement, and preserving the initializer on rejection."""

import cv2
import numpy as np
import pytest

from changedet.geometry import corner_error
from changedet.registration import ecc


def textured():
    ref = np.random.default_rng(543).integers(20, 220, (220, 300, 3), dtype=np.uint8)
    return cv2.GaussianBlur(ref, (7, 7), 1.5)


@pytest.mark.parametrize("unequal_size", [False, True])
def test_real_ecc_improves_known_geometry_in_correct_direction(unequal_size):
    ref = textured()
    truth = np.array([[1, -.015, 7], [.01, 1, -5], [.00002, -.00001, 1.]])
    size = (320, 240) if unequal_size else (300, 220)
    tgt = cv2.warpPerspective(ref, np.linalg.inv(truth), size)
    # Global exposure differences should not invalidate correlation-based refinement.
    tgt = np.clip(tgt.astype(float) * 0.85 + 15, 0, 255).astype(np.uint8)
    initial = truth.copy()
    initial[:2, 2] += [1.5, -1.0]
    originals = [x.copy() for x in (ref, tgt, initial)]
    H, info = ecc.refine(ref, tgt, initial)
    assert info["ecc_accepted"], info
    assert corner_error(H, truth, *size) < 0.5
    assert corner_error(H, truth, *size) < corner_error(initial, truth, *size)
    assert info["ecc_score_after"] > info["ecc_score_before"]
    for x, old in zip((ref, tgt, initial), originals):
        assert np.array_equal(x, old)


def test_failed_optimizer_cannot_mutate_initializer(monkeypatch):
    def fail(template, image, warp, *args):
        warp[:] = 0
        raise cv2.error("did not converge")
    monkeypatch.setattr(ecc.cv2, "findTransformECC", fail)
    ref = textured()
    initial = np.eye(3)
    H, info = ecc.refine(ref, ref, initial)
    assert np.array_equal(H, initial) and np.array_equal(initial, np.eye(3))
    assert info["ecc_status"] == "not_converged"


def test_large_update_is_rejected(monkeypatch):
    warp = np.eye(3, dtype=np.float32)
    warp[0, 2] = 30
    monkeypatch.setattr(ecc.cv2, "findTransformECC", lambda *a: (0.99, warp))
    ref = textured()
    H, info = ecc.refine(ref, ref, np.eye(3))
    assert np.array_equal(H, np.eye(3))
    assert info["ecc_status"] == "excessive_update"


def test_higher_optimizer_score_does_not_override_worse_common_pixel_score(monkeypatch):
    warp = np.eye(3, dtype=np.float32)
    warp[0, 2] = 2
    monkeypatch.setattr(ecc.cv2, "findTransformECC", lambda *a: (1.0, warp))
    ref = textured()
    H, info = ecc.refine(ref, ref, np.eye(3))
    assert np.array_equal(H, np.eye(3))
    assert info["ecc_status"] == "no_improvement"
    assert info["ecc_score_after"] < info["ecc_score_before"]


def test_no_initializer_texture_or_overlap():
    ref = textured()
    assert ecc.refine(ref, ref, None)[1]["ecc_status"] == "no_initializer"
    blank = np.zeros_like(ref)
    assert ecc.refine(blank, blank, np.eye(3))[1]["ecc_status"] == "no_texture"
    H = np.eye(3)
    H[0, 2] = 1000
    result, info = ecc.refine(ref, ref, H)
    assert np.array_equal(result, H)
    assert info["ecc_status"] == "insufficient_overlap"


def test_full_method_preserves_feature_estimate_when_ecc_fails(monkeypatch):
    H = np.eye(3)
    monkeypatch.setattr(ecc.cascade, "register", lambda *a: (H.copy(), {
        "status": "ok", "branch": "sift", "inliers": 35,
        "inlier_reprojection_px": 0.7,
    }))
    blank = np.zeros((50, 80, 3), dtype=np.uint8)
    result, info = ecc.register(blank, blank)
    assert np.array_equal(result, H)
    assert info["method"] == "cascade_ecc" and info["branch"] == "sift"
    assert info["feature_residual_before_ecc_px"] == 0.7
    assert info["ecc_status"] == "no_texture"
