import numpy as np

from changedet.metrics_extra import object_counts, projection_error


def test_object_matching_penalizes_merged_components():
    gt = np.zeros((50, 80), bool)
    gt[10:20, 10:20] = True
    gt[10:20, 30:40] = True
    valid = np.ones_like(gt)
    assert object_counts(gt, gt, valid) == (2, 0, 0)
    merged = gt.copy()
    merged[14:16, 20:30] = True
    # A single prediction cannot match two GT components.
    tp, fp, fn = object_counts(merged, gt, valid, iou_threshold=0.4)
    assert (tp, fp, fn) == (1, 0, 1)
    assert object_counts(np.zeros_like(gt), gt, valid) == (0, 0, 2)


def test_projection_error_has_correct_direction_and_failure():
    truth = np.eye(3)
    estimated = truth.copy()
    estimated[:2, 2] = [3, 4]
    assert projection_error(estimated, truth, (40, 60), (40, 60)) == 5
    assert np.isinf(projection_error(None, truth, (40, 60), (40, 60)))
