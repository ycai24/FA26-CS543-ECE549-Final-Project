"""Group nearby mask components into axis-aligned localization boxes.

Boxes are [x1, y1, x2, y2] with EXCLUSIVE upper bounds. Proximity groups are
computed from ORIGINAL component boxes, so enlarged enclosing boxes cannot
recruit unrelated detections merely by covering extra background. Grouping is
transitive: a chain A--B--C merges even if A and C are far apart. It is a spatial
heuristic, not a semantic claim that the regions belong to one physical object.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _boxes(boxes):
    array = np.asarray(boxes, dtype=float)
    if array.size == 0:
        return np.empty((0, 4), dtype=float)
    if array.ndim != 2 or array.shape[1] != 4 or not np.isfinite(array).all():
        raise ValueError("boxes must be a finite N x 4 array")
    if (array[:, 2:] <= array[:, :2]).any():
        raise ValueError("boxes must have positive width and height")
    return array


def component_boxes(mask, valid=None, min_area=64):
    """One tight box per connected mask component; no ground truth involved."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if valid is None:
        valid = np.ones(mask.shape, bool)
    if valid.shape != mask.shape or valid.dtype != bool:
        raise ValueError("valid must be a matching bool mask")
    if not isinstance(min_area, int) or min_area < 1:
        raise ValueError("min_area must be a positive integer")
    _, _, stats, _ = cv2.connectedComponentsWithStats((mask.astype(bool) & valid).astype(np.uint8), connectivity=8)
    result = []
    for x, y, width, height, area in stats[1:]:
        if area >= min_area:
            result.append([int(x), int(y), int(x + width), int(y + height)])
    return np.asarray(result, dtype=int).reshape(-1, 4)


def merge_nearby_boxes(boxes, max_gap_px=8.0):
    """Merge proximity-connected boxes using Euclidean edge-to-edge distance.

    Eight pixels is an illustrative default, not a validated optimal setting.
    Choose the gap on development data for the image resolution/application.
    """
    boxes = _boxes(boxes)
    if not np.isfinite(max_gap_px) or max_gap_px < 0:
        raise ValueError("max_gap_px must be finite and nonnegative")
    parent = list(range(len(boxes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            dx = max(a[0] - b[2], b[0] - a[2], 0.0)
            dy = max(a[1] - b[3], b[1] - a[3], 0.0)
            if np.hypot(dx, dy) <= max_gap_px:
                parent[root(j)] = root(i)
    groups = {}
    for i, box in enumerate(boxes):
        groups.setdefault(root(i), []).append(box)
    merged = []
    for members in groups.values():
        members = np.asarray(members)
        merged.append([*members[:, :2].min(axis=0), *members[:, 2:].max(axis=0)])
    return np.asarray(sorted(merged, key=lambda b: tuple(b)), dtype=float).reshape(-1, 4)


def irregular_regions(boxes, image_shape, max_gap_px=8.0, bridge_width_px=3):
    """Return separate raster regions and contour rings for proximity groups.

    Union the original rectangles, connecting nearby pairs with narrow straight
    bridges. Contours use integer pixel-center coordinates, with hole rings
    preserved. These localization regions are NOT the detector's pixel mask.
    Input boxes must be integer, exclusive-upper-bound image coordinates.
    """
    boxes = _boxes(boxes)
    if not np.isfinite(max_gap_px) or max_gap_px < 0:
        raise ValueError("max_gap_px must be finite and nonnegative")
    if not isinstance(bridge_width_px, int) or bridge_width_px < 1:
        raise ValueError("bridge_width_px must be a positive integer")
    if len(image_shape) != 2 or any(int(v) != v or v <= 0 for v in image_shape):
        raise ValueError("image_shape must contain two positive integers")
    height, width = map(int, image_shape)
    if (boxes != np.rint(boxes)).any() or (boxes[:, :2] < 0).any() or (boxes[:, 2:] > [width, height]).any():
        raise ValueError("boxes must have integer coordinates within the image")
    boxes = boxes.astype(int)
    parent = list(range(len(boxes)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = []
    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            dx = max(a[0] - b[2], b[0] - a[2], 0)
            dy = max(a[1] - b[3], b[1] - a[3], 0)
            distance = float(np.hypot(dx, dy))
            if distance <= max_gap_px:
                edges.append((distance, i, j))
    # A minimum spanning forest avoids redundant bridges and needless loops.
    bridges = []
    for _, i, j in sorted(edges):
        if root(i) != root(j):
            parent[root(j)] = root(i)
            bridges.append((i, j))
    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    regions = []
    for members in groups.values():
        region = np.zeros((height, width), np.uint8)
        for i in members:
            x1, y1, x2, y2 = boxes[i]
            region[y1:y2, x1:x2] = 1
        for i, j in bridges:
            if i not in members:
                continue
            a, b = boxes[i], boxes[j]
            # Closest pixel centers, using the middle of any shared axis range.
            pa, pb = [], []
            for axis in (0, 1):
                alo, ahi = a[axis], a[axis+2]-1
                blo, bhi = b[axis], b[axis+2]-1
                if ahi < blo:
                    u, v = ahi, blo
                elif bhi < alo:
                    u, v = alo, bhi
                else:
                    u = v = (max(alo, blo) + min(ahi, bhi)) // 2
                pa.append(int(u)); pb.append(int(v))
            cv2.line(region, tuple(pa), tuple(pb), 1, bridge_width_px)
        contours, hierarchy = cv2.findContours(region, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        rings = [c[:, 0, :].tolist() for c in contours]
        parents = hierarchy[0, :, 3].tolist() if hierarchy is not None else []
        regions.append(dict(component_indices=members, mask=region.astype(bool),
                            rings=rings, ring_parents=parents))
    return regions


def box_iou(predicted, truth):
    a, b = _boxes(predicted), _boxes(truth)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-12)


def box_counts(predicted, truth, iou_threshold=0.5):
    """One-to-one box matches; returns TP, FP, FN for localization evaluation."""
    if not np.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    iou = box_iou(predicted, truth)
    n_pred, n_true = iou.shape
    if not n_pred or not n_true:
        return 0, n_pred, n_true
    score = (iou >= iou_threshold) * (min(n_pred, n_true) + 1) + iou
    rows, cols = linear_sum_assignment(-score)
    tp = int((iou[rows, cols] >= iou_threshold).sum())
    return tp, n_pred - tp, n_true - tp
