"""Detection behavior, valid-region isolation, and mask cleanup."""

import cv2
import numpy as np
import pytest

from changedet.change._methods import METHODS
from changedet.change.normalized import change_map as normalized
from changedet.change.postprocess import cleanup
from changedet.metrics import otsu_threshold
from changedet.preprocessing import clahe_gamma, gamma_match


@pytest.mark.parametrize("name", list(METHODS))
def test_unchanged_images_have_no_detections(name):
    image = np.full((60, 80, 3), 100, np.uint8)
    valid = np.ones(image.shape[:2], bool)
    score = METHODS[name](image, image, valid)
    assert score.shape == valid.shape and np.isfinite(score).all()
    assert score.max() < 1e-6
    assert not (score >= otsu_threshold(score[valid])).any()


@pytest.mark.parametrize("name", ["normalized", "ssim", "gradient"])
def test_invalid_warp_pixels_do_not_create_change(name):
    image = np.random.default_rng(9).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    valid = np.ones(image.shape[:2], bool)
    valid[:, :15] = False
    target = image.copy()
    target[~valid] = 0
    score = METHODS[name](image, target, valid)
    assert not score[~valid].any()
    assert score[valid].max() < 0.001


def test_normalization_reduces_global_exposure_but_retains_local_change():
    ramp = np.tile(np.linspace(40, 150, 100, dtype=np.uint8), (80, 1))
    ref = np.repeat(ramp[:, :, None], 3, axis=2)
    target = np.clip(ref.astype(float) * 1.2 + 15, 0, 255).astype(np.uint8)
    target[25:45, 35:55] = 230
    valid = np.ones(ramp.shape, bool)
    score = normalized(ref, target, valid)
    outside = valid.copy()
    outside[25:45, 35:55] = False
    raw = METHODS["absdiff"](ref, target, valid)
    assert score[outside].mean() < raw[outside].mean() / 3
    assert score[25:45, 35:55].mean() > 0.15


@pytest.mark.parametrize("name", list(METHODS))
def test_local_patch_produces_stronger_change(name):
    ref = np.full((80, 100, 3), 70, np.uint8)
    target = ref.copy()
    target[25:55, 35:65] = 220
    score = METHODS[name](ref, target, np.ones(ref.shape[:2], bool))
    assert score[20:60, 30:70].max() > 0.1
    assert score[:10].max() < 0.001


def test_cleanup_removes_speckles_without_filling_invalid_holes():
    mask = np.zeros((80, 100), bool)
    mask[20:50, 30:60] = True
    mask[5, 5] = True
    valid = np.ones_like(mask)
    valid[30:35, 40:45] = False
    result = cleanup(mask, valid, min_area=20)
    assert not result[5, 5]
    assert result[25, 35]
    assert not result[~valid].any()
    assert mask[5, 5]  # Caller data was not modified.


def test_preprocessing_preserves_geometry_and_inputs():
    ref = np.random.default_rng(7).integers(20, 220, (70, 90, 3), dtype=np.uint8)
    tgt = (ref * 0.6).astype(np.uint8)
    old_ref, old_tgt = ref.copy(), tgt.copy()
    _, corrected = gamma_match(ref, tgt)
    assert abs(corrected.mean() - ref.mean()) < abs(tgt.mean() - ref.mean())
    a, b = clahe_gamma(ref, tgt)
    assert a.shape == ref.shape and b.shape == tgt.shape
    assert a.dtype == b.dtype == np.uint8
    assert np.array_equal(ref, old_ref) and np.array_equal(tgt, old_tgt)


@pytest.mark.parametrize("name", list(METHODS))
def test_identical_textured_images_do_not_trigger_otsu(name):
    image = np.random.default_rng(0).integers(0, 256, (100, 120, 3), dtype=np.uint8)
    valid = np.ones(image.shape[:2], bool)
    score = METHODS[name](image, image, valid)
    assert not ((score >= otsu_threshold(score)) & valid).any()
