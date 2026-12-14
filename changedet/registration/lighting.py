"""PolyHaven50 lighting sweeps. Render targets on demand from the existing PPMs."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..datasets import HPatchesDataset
from ..geometry import corner_error
from .compare import METHODS, grid_error, render_row

EVS = (-2, -1, 1, 2)
CASTS = {
    "warm2": (1.30, 1, 0.65),
    "warm1": (1.15, 1, 0.825),
    "cool1": (0.825, 1, 1.15),
    "cool2": (0.65, 1, 1.30),
}
SEED = 543


def lighting(rgb, ev=0, cast="neutral"):
    """Approximate the original HDR renderer's exposure curve on quantized RGB."""
    ramp = np.arange(256) / 255.0
    linear = ramp**2.2
    # Invert p/(1+p), multiply radiance by 2**EV and tone-map again.
    gain = 2.0**ev
    exposed = 255 * (gain * linear / (1 + (gain - 1) * linear)) ** (1 / 2.2)
    if cast == "neutral":
        return cv2.LUT(rgb, np.rint(exposed).astype(np.uint8))
    # Solve a single global scale to preserve mean BT.601 luma after clipping.
    hist = np.array([np.bincount(c.ravel(), minlength=256) for c in cv2.split(rgb)])
    weights = hist * np.array([0.299, 0.587, 0.114])[:, None]
    goal = (weights * exposed).sum()
    colored = np.array(CASTS[cast])[:, None] * exposed
    low, high = 0.0, 2.0
    for _ in range(16):
        mid = (low + high) / 2
        if (weights * np.minimum(colored * mid, 255)).sum() < goal:
            low = mid
        else:
            high = mid
    lut = np.rint(np.minimum(colored * mid, 255)).astype(np.uint8)
    return cv2.LUT(rgb, lut.T.copy().reshape(256, 1, 3))


def schedule(index):
    """Four joint draws per scene, balanced in exposure and cast, seeded by scene."""
    rng = np.random.default_rng([SEED, index])
    for c in CASTS:
        yield "C", 1, 0, c
    for k in range(2, 7):
        for ev in EVS:
            yield "VI", k, ev, "neutral"
        for c in CASTS:
            yield "VC", k, 0, c
    for k, ev, c in zip(
        rng.permutation(range(2, 7)), rng.permutation(EVS), rng.permutation(list(CASTS))
    ):
        yield "VIC", int(k), int(ev), str(c)


def process(job):
    data, out, index, scene, split = job
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    ds = HPatchesDataset(data, "v")
    ds.seqs = [scene]
    frames = {s.meta["k"]: s for s in ds}
    ref = frames[2].ref
    frames[1] = replace(frames[2], tgt=ref, H_gt=np.eye(3))
    records = []
    for group, k, ev, cast in schedule(index):
        pid = f"{scene.name}_{k}_{group}_{ev:+d}_{cast}"
        base = frames[k]
        sample = replace(base, pid=pid, tgt=lighting(base.tgt, ev, cast))
        panels = []
        for method, register in METHODS.items():
            start = perf_counter()
            H, info = register(ref, sample.tgt)
            elapsed = perf_counter() - start
            error = corner_error(H, sample.H_gt, *sample.tgt.shape[1::-1])
            records.append(
                dict(
                    pid=pid,
                    scene=scene.name,
                    split=split,
                    group=group,
                    target=k,
                    yaw_abs=5 * (k - 1),
                    ev=ev,
                    cast=cast,
                    method=method,
                    corner_err=error,
                    gt_grid_error_px=grid_error(H, sample),
                    reg_time_s=elapsed,
                    reg_failed=H is None,
                    inliers=info["inliers"],
                    matches=info["matches"],
                    status=info["status"],
                )
            )
            panels.append(render_row(sample, H, method, error))
        # Keep four native-resolution panels, with a smaller JPEG than the default.
        path = out / "comparisons" / "_".join(group) / f"{pid}.jpg"
        if not cv2.imwrite(
            str(path),
            cv2.cvtColor(np.vstack(panels), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        ):
            raise OSError(path)
    return records


def run(data, sources, out, workers):
    scenes = HPatchesDataset(data, "v").seqs
    splits = {p.stem: p.parent.name for p in sources.glob("*/*.ppm")}
    jobs = [(data, out, i, s, splits[s.name]) for i, s in enumerate(scenes)]
    raw = out / "metrics" / "raw" / "lighting"
    raw.mkdir(parents=True, exist_ok=False)
    for group in ("C", "V_I", "V_C", "V_I_C"):
        (out / "comparisons" / group).mkdir(parents=True, exist_ok=False)
    config = dict(
        seed=SEED,
        ev=EVS,
        rgb_gain=CASTS,
        opencv=cv2.__version__,
        workers=workers,
        data=str(data),
        sources=str(sources),
        ratio=0.75,
        ransac_px=3,
        orb_features=3000,
    )
    (raw / "config.json").write_text(json.dumps(config, indent=2))
    with (
        ProcessPoolExecutor(workers) as pool,
        (raw / "per_pair.csv").open("x", newline="") as f,
    ):
        for i, rows in enumerate(pool.map(process, jobs)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(i + 1, len(jobs), rows[0]["scene"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/polyhaven50"))
    parser.add_argument("--sources", type=Path, default=Path("data/synth/sources"))
    parser.add_argument("--out", type=Path, default=Path("results/polyhaven50"))
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
