import numpy as np
import pytest
from changedet.change.seasonal import refine


def test_identical_pair_and_invalid_support_do_not_create_changes():
    rng = np.random.default_rng(543)
    ref = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    valid = np.ones(ref.shape[:2], bool)
    assert not refine(ref, ref.copy(), valid)[0].any()
    valid[:] = False
    assert not refine(ref, 255-ref, valid, suppress_vegetation=True)[0].any()


def test_optional_vegetation_filter_removes_green_candidates_without_mutating_inputs():
    ref = np.full((80, 100, 3), 20, np.uint8)
    target = np.full_like(ref, [0, 255, 0])
    valid = np.ones(ref.shape[:2], bool)
    before = target.copy()
    plain = refine(ref, target, valid, threshold=.1, min_area=1)[0]
    filtered, _, vegetation = refine(ref, target, valid, threshold=.1,
                                     suppress_vegetation=True, min_area=1)
    assert plain.sum() > 1000
    assert vegetation.all() and not filtered.any()
    np.testing.assert_array_equal(target, before)


def test_valid_support_is_preserved_after_cleanup():
    rng = np.random.default_rng(1)
    ref = rng.integers(0, 256, (80, 100, 3), dtype=np.uint8)
    target = 255-ref
    valid = np.ones(ref.shape[:2], bool)
    valid[:, 40:50] = False
    mask, score, vegetation = refine(ref, target, valid, threshold=.1,
                                    suppress_vegetation=True)
    assert not mask[~valid].any() and not score[~valid].any()
    assert not vegetation[~valid].any()


def test_reject_invalid_parameters():
    ref = np.zeros((30, 40, 3), np.uint8)
    valid = np.ones(ref.shape[:2], bool)
    for value in [0, 1.1, np.nan]:
        with pytest.raises(ValueError): refine(ref, ref, valid, threshold=value)
    for value in [0, 2, 1.5]:
        with pytest.raises(ValueError): refine(ref, ref, valid, vegetation_dilation=value)
