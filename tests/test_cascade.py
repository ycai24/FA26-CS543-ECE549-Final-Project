"""Branch selection and honest failure reporting for the registration cascade."""

import cv2
import numpy as np
import pytest

from changedet.geometry import corner_error
from changedet.registration import cascade


def supported(**changes):
    return dict(status="ok", inliers=40, matches=60, inlier_ratio=2 / 3,
                inlier_reprojection_px=0.8, **changes)


def test_strong_orb_does_not_pay_for_sift(monkeypatch):
    H = np.eye(3)
    monkeypatch.setattr(cascade.orb, "register_tuned", lambda *a: (H, supported()))
    def unexpected(*a):
        pytest.fail("SIFT should not run when ORB passes the support checks")
    monkeypatch.setattr(cascade.sift, "register", unexpected)
    result, info = cascade.register(None, None)
    assert result is H
    assert info["branch"] == "orb" and info["fallback_reason"] == "ok"


@pytest.mark.parametrize("reason,updates", [
    ("too_few_inliers", {"inliers": 8}),
    ("low_inlier_ratio", {"inlier_ratio": 0.1}),
    ("large_residual", {"inlier_reprojection_px": 4}),
])
def test_weak_orb_falls_back_to_supported_sift(monkeypatch, reason, updates):
    orb_info = {**supported(), **updates}
    H_sift = np.array([[1, 0, 5], [0, 1, -2], [0, 0, 1.]])
    monkeypatch.setattr(cascade.orb, "register_tuned", lambda *a: (np.eye(3), orb_info))
    monkeypatch.setattr(cascade.sift, "register", lambda *a: (H_sift, supported()))
    H, info = cascade.register(None, None)
    assert H is H_sift
    assert info["branch"] == "sift" and info["fallback_reason"] == reason
    assert info["orb_inliers"] == orb_info["inliers"]


def test_both_weak_models_report_failure(monkeypatch):
    monkeypatch.setattr(cascade.orb, "register_tuned", lambda *a: (None, {"status": "insufficient_features"}))
    monkeypatch.setattr(cascade.sift, "register", lambda *a: (np.eye(3), {**supported(), "inliers": 6}))
    H, info = cascade.register(None, None)
    assert H is None and info["status"] == "insufficient_support"
    assert info["branch"] == "failed"


def test_cascade_recovers_known_transform_and_handles_blank_images():
    cv2.setRNGSeed(0)
    ref = np.random.default_rng(321).integers(0, 256, (320, 400, 3), dtype=np.uint8)
    ref = cv2.GaussianBlur(ref, (3, 3), 0.8)
    truth = np.array([[1, -.02, 10], [.015, 1, -8], [.00003, -.00002, 1.]])
    tgt = cv2.warpPerspective(ref, np.linalg.inv(truth), (420, 340))
    H, info = cascade.register(ref, tgt)
    assert H is not None, info
    assert corner_error(H, truth, 420, 340) < 2
    blank = np.zeros_like(ref)
    H, info = cascade.register(blank, blank)
    assert H is None and info["branch"] == "failed"


def test_all_failed_registrations_are_scored_end_to_end():
    from changedet.datasets import Sample
    from changedet.evaluate import evaluate

    image = np.zeros((40, 60, 3), dtype=np.uint8)
    valid = np.ones(image.shape[:2], dtype=bool)
    sample = Sample("blank", "test", image, image, H_gt=np.eye(3),
                    mask_gt=valid.copy(), valid=valid)
    rows, summary, curves = evaluate(
        [sample], register="changedet.registration.cascade:register",
        change="absdiff", sample_rate=1.0, verbose=False,
    )
    assert rows[0]["reg_failed"]
    assert summary["test"]["registration"]["failures"] == 1
    assert summary["test"]["change"]["AP"] == 0
    assert summary["test"]["change"]["best_f1"] == 0
    assert summary["test"]["change"]["recall"] == 0
