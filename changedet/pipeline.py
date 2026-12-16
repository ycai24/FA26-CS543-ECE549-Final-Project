"""Run the complete classical pipeline on one image pair and save inspectable outputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .change._methods import METHODS as DETECTORS
from .change.postprocess import cleanup
from .change.boxes import component_boxes, merge_nearby_boxes, irregular_regions
from .evaluate import _json_safe
from .geometry import warp_to_ref
from .metrics import otsu_threshold
from .registration._methods import ALL_METHODS
from .registration.preprocessed import register as preprocessed
from .registration.visualize import read_rgb, save_rgb

REGISTRATIONS = {**ALL_METHODS, "preprocessed_cascade_ecc": preprocessed}


def run(ref, tgt, out, registration="cascade_ecc", detector="normalized",
        threshold="otsu", clean_mask=True, min_area=64, box_gap_px=8.0, bridge_width_px=3):
    if not np.isfinite(box_gap_px) or box_gap_px < 0:
        raise ValueError("box_gap_px must be finite and nonnegative")
    if not isinstance(bridge_width_px, int) or bridge_width_px < 1:
        raise ValueError("bridge_width_px must be a positive integer")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    save_rgb(out / "reference.png", ref)
    save_rgb(out / "target.png", tgt)
    start = perf_counter()
    H, info = REGISTRATIONS[registration](ref, tgt)
    registration_s = perf_counter() - start
    score = np.zeros(ref.shape[:2], np.float32)
    valid = np.zeros(ref.shape[:2], bool)
    mask = valid.copy()
    change_s = 0.0
    warp_s = 0.0
    thr = float("inf")
    if H is not None:
        start_warp = perf_counter()
        aligned, valid = warp_to_ref(tgt, H, ref.shape)
        warp_s = perf_counter() - start_warp
        save_rgb(out / "aligned.png", aligned)
        np.save(out / "H.npy", H)
        start = perf_counter()
        score = DETECTORS[detector](ref, aligned, valid)
        thr = otsu_threshold(score[valid]) if threshold == "otsu" else float(threshold)
        mask = (score >= thr) & valid
        if clean_mask:
            mask = cleanup(mask, valid, min_area=min_area)
        change_s = perf_counter() - start
    np.save(out / "score.npy", score)
    for name, array in [("mask.png", mask), ("valid.png", valid)]:
        cv2.imwrite(str(out / name), array.astype(np.uint8) * 255)
    heatmap = cv2.applyColorMap(np.rint(np.clip(score, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heatmap[~valid] = 180
    cv2.imwrite(str(out / "change_heatmap.png"), heatmap)
    overlay = ref.copy()
    overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.array([255, 30, 30])).astype(np.uint8)
    save_rgb(out / "overlay.png", overlay)
    start_boxes = perf_counter()
    original_boxes = component_boxes(mask, valid, min_area=min_area)
    boxes = merge_nearby_boxes(original_boxes, box_gap_px)
    regions = irregular_regions(original_boxes, mask.shape, box_gap_px, bridge_width_px)
    box_time_s = perf_counter() - start_boxes
    boxed = ref.copy()
    for x1, y1, x2, y2 in boxes:
        # OpenCV rectangles have inclusive endpoints; stored coordinates do not.
        cv2.rectangle(boxed, (int(x1), int(y1)), (int(x2)-1, int(y2)-1), (0, 210, 100), 2)
    save_rgb(out / "boxes.png", boxed)
    (out / "boxes.json").write_text(json.dumps(dict(
        coordinate_convention="xyxy with exclusive x2/y2, reference coordinates",
        component_boxes=original_boxes.tolist(), merged_boxes=boxes.tolist(),
        max_gap_px=box_gap_px, min_area=min_area,
        grouping="proximity graph on original component boxes; transitive groups",
    ), indent=2))
    outlined = ref.copy()
    for region in regions:
        contours = [np.asarray(ring, np.int32).reshape(-1, 1, 2) for ring in region["rings"]]
        cv2.drawContours(outlined, contours, -1, (255, 155, 0), 2)
    save_rgb(out / "outlines.png", outlined)
    (out / "outlines.json").write_text(json.dumps(dict(
        coordinate_convention="integer pixel centers on reference grid; closed contour rings",
        regions=[{k: v for k, v in region.items() if k != "mask"} for region in regions],
        ring_parents="-1 means outer boundary; other values index the containing ring",
        max_gap_px=box_gap_px, bridge_width_px=bridge_width_px,
        purpose="localization only; rectangle unions and bridges do not alter predicted mask",
    ), indent=2))
    report = dict(registration=registration, detector=detector, threshold=thr,
                  bridge_width_px=bridge_width_px, outline_regions=len(regions),
                  box_gap_px=box_gap_px, boxes_before=len(original_boxes), boxes_after=len(boxes),
                  box_time_s=box_time_s,
                  cleanup=clean_mask, min_area=min_area, registration_s=registration_s,
                  detection_s=change_s, warp_s=warp_s, pipeline_compute_s=registration_s+warp_s+change_s+box_time_s,
                  registration_failed=H is None,
                  overlap_fraction=float(valid.mean()), changed_pixels=int(mask.sum()), **info)
    (out / "report.json").write_text(json.dumps(_json_safe(report), indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", required=True, type=Path)
    p.add_argument("--tgt", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--registration", choices=REGISTRATIONS, default="cascade_ecc")
    p.add_argument("--detector", choices=DETECTORS, default="normalized")
    p.add_argument("--threshold", default="otsu")
    p.add_argument("--no-cleanup", action="store_true")
    p.add_argument("--min-area", type=int, default=64)
    p.add_argument("--box-gap", type=float, default=8.0, help="Maximum box edge gap in pixels; starting value, not calibrated")
    p.add_argument("--bridge-width", type=int, default=3, help="Width of localization bridges in pixels")
    a = p.parse_args()
    report = run(read_rgb(a.ref), read_rgb(a.tgt), a.out, a.registration,
                 a.detector, a.threshold, not a.no_cleanup, a.min_area, a.box_gap, a.bridge_width)
    print(json.dumps(_json_safe(report), indent=2))


if __name__ == "__main__":
    main()
