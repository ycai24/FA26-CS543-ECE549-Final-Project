"""Reproducible development/held-out experiments for the complete project.

Run prepare once, synthetic after implementation is frozen, and real once a
pairs.csv manifest exists. No method is selected using held-out measurements.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from . import synth
from .change._methods import METHODS as DETECTORS
from .datasets import SynthDataset, open_dataset
from .evaluate import _json_safe, evaluate, write_results
from .geometry import warp_to_ref
from .metrics import confusion, prf_iou
from .pipeline import REGISTRATIONS

THRESHOLDS = {
    "absdiff": [0.01, 0.02, 0.04, 0.08, 0.12, 0.20, 0.30],
    "normalized": [0.01, 0.02, 0.04, 0.08, 0.12, 0.20, 0.30],
    "ssim": [0.01, 0.025, 0.05, 0.10, 0.20, 0.30],
    "gradient": [0.10, 0.25, 0.50, 0.75],
}


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def prepare(data, n_dev=8, n_test=16):
    """Disjoint source photos as well as different generator seeds."""
    names, images = synth.load_sources()
    ordered = sorted(zip(names, images), key=lambda x: x[0])
    if len(ordered) < 8:
        raise ValueError("Need at least eight available source images for disjoint splits")
    hashes = {}
    manifest = {}
    for split, entries in [("development", ordered[::2]), ("test", ordered[1::2])]:
        folder = data / "sources" / split
        folder.mkdir(parents=True, exist_ok=False)
        manifest[split] = []
        for i, (name, image) in enumerate(entries):
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in hashes:
                raise ValueError("Duplicate source content across split construction")
            hashes[digest] = split
            filename = f"{i:02d}.png"
            cv2.imwrite(str(folder / filename), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            manifest[split].append(dict(name=name, file=filename, sha256=digest))
    (data / "source_splits.json").write_text(json.dumps(manifest, indent=2))
    for split, n, seed in [("development", n_dev, 543), ("test", n_test, 1543)]:
        synth.generate(data / split, n_pairs=n, which="all", src_dir=data / "sources" / split,
                       cfg=synth.GenConfig(seed=seed), verbose=True)
    return manifest


def tune(data, out):
    """Choose global pixel thresholds on oracle-aligned development images only."""
    ds = SynthDataset(data / "development")
    records = []
    selected = {}
    for name, detector in DETECTORS.items():
        counts = np.zeros((len(THRESHOLDS[name]), 3), dtype=np.int64)
        print("Development threshold selection:", name, flush=True)
        for sample in ds:
            aligned, footprint = warp_to_ref(sample.tgt, sample.H_gt, sample.ref.shape)
            region = sample.valid & footprint
            score = detector(sample.ref, aligned, region)
            for i, threshold in enumerate(THRESHOLDS[name]):
                prediction = (score >= threshold) & region
                counts[i] += confusion(prediction, sample.mask_gt, sample.valid)[:3]
        options = []
        for threshold, (tp, fp, fn) in zip(THRESHOLDS[name], counts):
            row = dict(method=name, threshold=threshold, **prf_iou(int(tp), int(fp), int(fn)))
            records.append(row)
            options.append(row)
        best = max(options, key=lambda r: (r["f1"], r["threshold"]))
        selected[name] = best
    selected["best_detector"] = max(DETECTORS, key=lambda name: selected[name]["f1"])
    selected["selection_data"] = "oracle-aligned development split only"
    selected["cleanup_min_area"] = 64
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "development_thresholds.csv", records)
    (out / "frozen_settings.json").write_text(json.dumps(_json_safe(selected), indent=2))
    return selected


def summarize(name, rows):
    result = dict(run=name, pairs=len(rows))
    if rows and "tp" in rows[0]:
        tp, fp, fn, tn = [sum(int(r[k]) for r in rows) for k in ["tp", "fp", "fn", "tn"]]
        result.update(prf_iou(tp, fp, fn))
        result["false_positive_rate"] = fp / (fp + tn) if fp + tn else float("nan")
        otp, ofp, ofn = [sum(int(r[k]) for r in rows) for k in ["object_tp", "object_fp", "object_fn"]]
        result.update({"region_" + k: v for k, v in prf_iou(otp, ofp, ofn).items()})
        result["mean_detection_ms"] = 1000 * float(np.mean([r["cd_time_s"] for r in rows]))
        if "pipeline_time_s" in rows[0]:
            result["mean_pipeline_ms"] = 1000 * float(np.mean([float(r["pipeline_time_s"]) for r in rows]))
    result["mean_registration_ms"] = 1000 * float(np.mean([r["reg_time_s"] for r in rows]))
    result["registration_failures"] = sum(bool(r["reg_failed"]) for r in rows)
    if rows and "corner_err" in rows[0]:
        error = np.array([r["corner_err"] for r in rows])
        result.update(success_5px=float((error <= 5).mean()), median_corner_px=float(np.median(error)))
    return result


def execute(ds, out, name, register, detector, threshold, clean=False, perturb=None, cache=None):
    dest = out / name
    if (dest / "summary.json").exists():
        previous = json.loads((dest / "summary.json").read_text())["config"]
        expected = dict(register=register, change=detector, threshold=threshold, cleanup=clean)
        if any(previous.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Saved run settings differ: {dest}; choose a new output directory")
        print("Reusing completed run:", name, flush=True)
        with (dest / "per_pair.csv").open() as file:
            # Reload only when resuming; normalize types used by aggregation.
            rows = list(csv.DictReader(file))
        for row in rows:
            for key in ["tp", "fp", "fn", "tn", "object_tp", "object_fp", "object_fn"]:
                if key in row:
                    row[key] = int(row[key])
            for key in ["cd_time_s", "reg_time_s", "corner_err"]:
                if key in row:
                    row[key] = float(row[key])
            row["reg_failed"] = row["reg_failed"] == "True"
        return summarize(name, rows)
    print("Experiment:", name, flush=True)
    cv2.setRNGSeed(0)
    rows, summary, curves = evaluate(ds, register=register, change=detector, threshold=str(threshold),
                                     clean_mask=clean, perturb=perturb, registration_cache=cache)
    write_results(dest, rows, summary, curves, dict(register=register, change=detector,
                  threshold=threshold, cleanup=clean, min_area=64, sample_rate=0.05,
                  seed=0, threads=1, opencv=cv2.__version__))
    return summarize(name, rows)


def synthetic(data, out):
    settings = tune(data, out) if not (out / "frozen_settings.json").exists() else json.loads((out / "frozen_settings.json").read_text())
    ds = SynthDataset(data / "test")
    comparisons = []
    for name in DETECTORS:
        for clean in [False, True]:
            comparisons.append(execute(ds, out, f"oracle_{name}_{'clean' if clean else 'raw'}", "oracle",
                                      name, settings[name]["threshold"], clean))
    best = settings["best_detector"]
    for name, fn in REGISTRATIONS.items():
        cache = {}
        spec = f"{fn.__module__}:{fn.__name__}"
        for clean in [False, True]:
            comparisons.append(execute(ds, out, f"endtoend_{name}_{'clean' if clean else 'raw'}", spec,
                                      best, settings[best]["threshold"], clean, cache=cache))
    subset = SynthDataset(data / "test", sets=["viewpoint_16"])
    for clean in [False, True]:
        comparisons.append(execute(subset, out, f"misalignment_{'clean' if clean else 'raw'}", "oracle",
                                   best, settings[best]["threshold"], clean, perturb=[0, 1, 2, 4, 8]))
    save_csv(out / "comparison.csv", comparisons)
    return comparisons


def real(data, out, settings_file, limit=None):
    settings = json.loads(settings_file.read_text())
    ds = open_dataset("pairs", data, ["test"], limit)
    best = settings["best_detector"]
    comparisons = []
    methods = {"identity": None, **REGISTRATIONS}
    for name, fn in methods.items():
        cache = {}
        spec = "identity" if fn is None else f"{fn.__module__}:{fn.__name__}"
        for clean in [False, True]:
            comparisons.append(execute(ds, out, f"{name}_{'clean' if clean else 'raw'}", spec,
                                      best, settings[best]["threshold"], clean, cache=cache))
    save_csv(out / "comparison.csv", comparisons)
    return comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "synthetic", "real"])
    p.add_argument("--data", type=Path, default=Path("data/final"))
    p.add_argument("--out", type=Path, default=Path("results/final_synthetic"))
    p.add_argument("--n-dev", type=int, default=8)
    p.add_argument("--n-test", type=int, default=16)
    p.add_argument("--settings", type=Path, default=Path("results/final_synthetic/frozen_settings.json"))
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    cv2.setNumThreads(1)
    if a.stage == "prepare":
        prepare(a.data, a.n_dev, a.n_test)
    elif a.stage == "synthetic":
        synthetic(a.data, a.out)
    else:
        real(a.data, a.out, a.settings, a.limit)


if __name__ == "__main__":
    main()
