import numpy as np
import pytest

from changedet.change.boxes import component_boxes, merge_nearby_boxes, box_iou, box_counts


def test_close_fragments_merge_while_distant_object_remains_separate():
    mask = np.zeros((80, 160), bool)
    mask[20:40, 10:30] = True
    mask[20:40, 35:55] = True  # Five-pixel empty gap.
    mask[20:40, 110:135] = True
    boxes = component_boxes(mask)
    merged = merge_nearby_boxes(boxes, 5)
    assert merged.tolist() == [[10, 20, 55, 40], [110, 20, 135, 40]]
    assert len(merge_nearby_boxes(boxes, 4)) == 3
    assert mask.sum() == 1300  # Grouping did not fill or change the pixel mask.


def test_distance_is_edge_to_edge_and_diagonal_is_euclidean():
    boxes = [[0, 0, 100, 10], [103, 14, 110, 20]]
    assert len(merge_nearby_boxes(boxes, 5)) == 1  # sqrt(3**2 + 4**2).
    assert len(merge_nearby_boxes(boxes, 4.9)) == 2


def test_enclosing_rectangle_does_not_recruit_unrelated_box():
    boxes = [[0, 0, 10, 30], [10, 20, 30, 30], [22, 2, 26, 6]]
    # First two overlap/touch, but their enlarged enclosing box would cover the third.
    assert len(merge_nearby_boxes(boxes, 0)) == 2


def test_grouping_is_transitive_and_independent_of_input_order():
    boxes = [[0, 0, 10, 10], [14, 0, 24, 10], [28, 0, 38, 10]]
    expected = [[0, 0, 38, 10]]
    assert merge_nearby_boxes(boxes, 4).tolist() == expected
    assert merge_nearby_boxes(boxes[::-1], 4).tolist() == expected


def test_huge_box_does_not_get_credit_for_containing_everything():
    assert box_iou([[0, 0, 100, 100]], [[10, 10, 20, 20]])[0, 0] == pytest.approx(.01)
    assert box_counts([[0, 0, 100, 100]], [[10, 10, 20, 20]]) == (0, 1, 1)
    assert box_counts([[10, 10, 20, 20]], [[10, 10, 20, 20]]) == (1, 0, 0)


def test_one_box_cannot_match_two_true_regions():
    assert box_counts([[0, 0, 20, 10]], [[0, 0, 10, 10], [10, 0, 20, 10]], .5) == (1, 0, 1)


def test_empty_and_invalid_inputs():
    assert merge_nearby_boxes([], 5).shape == (0, 4)
    assert box_counts([], [[0, 0, 10, 10]]) == (0, 0, 1)
    for gap in [-1, np.nan, np.inf]:
        with pytest.raises(ValueError):merge_nearby_boxes([], gap)
    with pytest.raises(ValueError):merge_nearby_boxes([[5, 5, 1, 1]], 8)


def test_irregular_union_preserves_step_and_excludes_empty_corner():
    from changedet.change.boxes import irregular_regions
    regions = irregular_regions([[45, 15, 115, 50], [25, 45, 60, 95]], (110, 140), 0)
    assert len(regions) == 1
    region = regions[0]
    assert region['mask'][20, 100] and region['mask'][80, 30]
    assert not region['mask'][80, 100]  # Enclosing rectangle would include this.
    assert len(region['rings'][0]) > 4


def test_irregular_bridge_connects_nearby_only_and_preserves_input():
    from changedet.change.boxes import irregular_regions
    boxes = np.array([[10, 10, 30, 30], [34, 34, 54, 54], [80, 10, 90, 20]])
    original = boxes.copy()
    regions = irregular_regions(boxes, (70, 100), 6, 3)
    assert len(regions) == 2
    joined = next(r for r in regions if len(r['component_indices']) == 2)
    import cv2
    assert cv2.connectedComponents(joined['mask'].astype(np.uint8), connectivity=8)[0] == 2
    assert joined['mask'][32, 32]
    np.testing.assert_array_equal(boxes, original)


def test_irregular_regions_preserve_holes_and_separate_group_identity():
    from changedet.change.boxes import irregular_regions
    boxes = [[0, 0, 30, 5], [0, 25, 30, 30], [0, 0, 5, 30], [25, 0, 30, 30], [12, 12, 16, 16]]
    regions = irregular_regions(boxes, (40, 40), 0)
    assert len(regions) == 2
    ring = next(r for r in regions if len(r['component_indices']) == 4)
    assert not ring['mask'][14, 14]
    assert len(ring['rings']) == 2 and 0 in ring['ring_parents']


def test_irregular_empty_and_invalid_arguments():
    from changedet.change.boxes import irregular_regions
    assert irregular_regions([], (20, 30)) == []
    for width in [0, -1, 1.5]:
        with pytest.raises(ValueError): irregular_regions([], (20, 30), bridge_width_px=width)
    for boxes in [[[-1, 0, 5, 5]], [[0, 0, 31, 5]], [[0.5, 0, 5, 5]]]:
        with pytest.raises(ValueError): irregular_regions(boxes, (20, 30))
