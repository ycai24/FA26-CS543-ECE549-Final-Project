"""Search PolyHaven50 development scenes, freeze candidates, then validate separately."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from ..datasets import Sample, load_rgb
from ..geometry import corner_error, normalize_h
from ..metrics import registration_summary
from ._features import fit_matches
from .lighting import lighting

BASE = {
    "sift": dict(nfeatures=0, ratio=0.75, ransac_px=3),
    "orb": dict(nfeatures=3000, ratio=0.75, ransac_px=3),
}
RATIOS = (0.65, 0.70, 0.75, 0.80, 0.85)
THRESHOLDS = (1, 2, 3, 5)
FEATURES = {"sift": (0,), "orb": (1000, 2000, 3000, 5000)}


def cases(root, split):
    """Use only Step 5 input metadata. No previous scores enter selection."""
    names = {p.stem for p in (root / "data/synth/sources" / split).glob("*.ppm")}
    with (root / "results/polyhaven50/metrics/sift.csv").open() as f:
        rows = [
            {
                k: r[k]
                for k in ("pid", "scene", "group", "target", "yaw_abs", "ev", "cast")
            }
            for r in csv.DictReader(f)
            if r["split"] == split
        ]
    if (
        names != {r["scene"] for r in rows}
        or len(names) != {"tune": 40, "validation": 10}[split]
    ):
        raise ValueError("Step 5 split mismatch")
    if split == "validation":
        return rows
    selected = [r for r in rows if r["group"] in ("V", "I")]
    # Take the largest available yaw per compound condition, cycling through ties.
    for i, scene in enumerate(sorted(n for n in names if n.startswith("v_"))):
        for g in ("VI", "VC", "VIC"):
            pool = [r for r in rows if r["scene"] == scene and r["group"] == g]
            largest = max(int(r["yaw_abs"]) for r in pool)
            tied = sorted(
                [r for r in pool if int(r["yaw_abs"]) == largest],
                key=lambda r: r["pid"],
            )
            selected.append(tied[i % len(tied)])
    return selected


def sample_for(root, r):
    folder = root / "data/polyhaven50" / r["scene"]
    k = int(r["target"])
    ref = load_rgb(folder / "1.ppm")
    tgt = load_rgb(folder / f"{k}.ppm")
    H = (
        np.eye(3)
        if k == 1
        else normalize_h(np.linalg.inv(np.loadtxt(folder / f"H_1_{k}")))
    )
    # The illumination-only targets are already exposed in the source PPMs.
    if r["group"] not in ("V", "I"):
        tgt = lighting(tgt, int(r["ev"]), r["cast"])
    return Sample(r["pid"], r["group"], ref, tgt, H_gt=H)


def search_pair(job):
    root, r = job
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    s = sample_for(root, r)
    ref, tgt = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (s.ref, s.tgt)]
    scores = {}
    for method, counts in FEATURES.items():
        for n in counts:
            if method == "sift":
                detector, norm = cv2.SIFT_create(nfeatures=n), cv2.NORM_L2
            else:
                detector, norm = cv2.ORB_create(nfeatures=n), cv2.NORM_HAMMING
            kr, dr = detector.detectAndCompute(ref, None)
            kt, dt = detector.detectAndCompute(tgt, None)
            neighbors = (
                cv2.BFMatcher(norm).knnMatch(dt, dr, k=2)
                if min(len(kr), len(kt)) >= 4
                else []
            )
            for ratio, threshold in product(RATIOS, THRESHOLDS):
                H, _ = fit_matches(kr, kt, neighbors, {}, ratio, threshold)
                scores[method, n, ratio, threshold] = corner_error(
                    H, s.H_gt, *tgt.shape[::-1]
                )
    return scores


def rank(row):
    """Maximize 5 px and then 3 px success before minimizing median error."""
    return (
        -row["success@5px"],
        -row["success@3px"],
        row["median_corner_err"],
        row["nfeatures"],
    )


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def search(root, out):
    tune = cases(root, "tune")
    validation = cases(root, "validation")
    if (
        len(tune) != 260
        or len(validation) != 290
        or {r["scene"] for r in tune} & {r["scene"] for r in validation}
    ):
        raise ValueError("Unexpected split or overlapping scenes")
    out.mkdir(parents=True, exist_ok=False)
    save_csv(out / "tune_cases.csv", tune)
    scores = {}
    with ProcessPoolExecutor(2) as pool:
        for i, result in enumerate(pool.map(search_pair, [(root, r) for r in tune]), 1):
            for key, value in result.items():
                scores.setdefault(key, []).append(value)
            if i % 20 == 0:
                print(i, "/ 260", flush=True)
    table = []
    for (method, n, ratio, t), errors in scores.items():
        table.append(
            dict(
                method=method,
                nfeatures=n,
                ratio=ratio,
                ransac_px=t,
                **registration_summary(errors),
            )
        )
    table.sort(key=lambda r: (r["method"], rank(r)))
    save_csv(out / "grid.csv", table)
    np.savez_compressed(
        out / "corner_errors.npz",
        **{"_".join(map(str, k)): v for k, v in scores.items()},
    )
    selected = {}
    for method in BASE:
        best = next(r for r in table if r["method"] == method)
        selected[method] = {k: best[k] for k in BASE[method]}
        print(best, flush=True)
    (out / "candidates.json").write_text(json.dumps(selected, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/tuning"))
    search(Path.cwd(), parser.parse_args().out)
