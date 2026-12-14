"""Step 8: full-resolution HPatches evaluation with fixed Step 6 parameters."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import cv2

from ..datasets import HPatchesDataset
from ..geometry import corner_error
from .compare import grid_error
from ._methods import METHODS


def measure(job):
    """Store the actual homographies for auditing and later rendering."""
    index, scene, dest = job
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    ds = HPatchesDataset(scene.parent)
    ds.seqs = [scene]
    records = []
    names = list(METHODS)
    for s in ds:
        h, w = s.tgt.shape[:2]
        start_at = (index * 5 + s.meta["k"] - 2) % len(names)
        for method in names[start_at:] + names[:start_at]:
            start = perf_counter()
            H, info = METHODS[method](s.ref, s.tgt)
            seconds = perf_counter() - start
            # Score all four native target corners, even those beyond the reference.
            row = dict(
                pid=s.pid,
                scene=scene.name,
                group=scene.name[0],
                target=s.meta["k"],
                width=w,
                height=h,
                method=method,
                corner_err=corner_error(H, s.H_gt, w, h),
                grid_px=grid_error(H, s),
                reg_time_s=seconds,
                reg_failed=H is None,
                status=info["status"],
                kp_ref=info["kp_ref"],
                kp_tgt=info["kp_tgt"],
                matches=info["matches"],
                inliers=info["inliers"],
                inlier_ratio=info["inlier_ratio"],
                inlier_reprojection_px=info.get("inlier_reprojection_px"),
                H=None if H is None else H.tolist(),
            )
            records.append(row)
    path = dest / (scene.name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, default=float).replace("Infinity", '"inf"'))
    tmp.replace(path)
    return scene.name


def run(data, out, workers, resume):
    ds = HPatchesDataset(data)
    dest = out / "metrics" / "estimates"
    dest.mkdir(parents=True, exist_ok=resume)
    config = dict(
        data=str(data),
        opencv=cv2.__version__,
        workers=workers,
        threads_per_worker=1,
        resolution="native",
        direction="target to reference",
        seed=0,
        settings={
            "sift": [0.75, 3, 0],
            "orb": [0.75, 3, 3000],
            "orb_tuned": [0.70, 5, 5000],
        },
        parameters=["ratio", "ransac_px", "nfeatures"],
        methods={m: f"{f.__module__}:{f.__name__}" for m, f in METHODS.items()},
    )
    manifest = out / "metrics/config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Resume settings differ")
    manifest.write_text(json.dumps(config, indent=2))
    jobs = [
        (i, s, dest)
        for i, s in enumerate(ds.seqs)
        if not (dest / (s.name + ".json")).exists()
    ]
    # Schedule larger scenes first to reduce idle time at the end of the run.
    jobs.sort(key=lambda j: -(j[1] / "1.ppm").stat().st_size)
    with ProcessPoolExecutor(workers) as pool:
        pending = [pool.submit(measure, job) for job in jobs]
        for i, future in enumerate(as_completed(pending), 1):
            name = future.result()
            print(i, len(jobs), name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/hpatches-sequences-release")
    )
    parser.add_argument("--out", type=Path, default=Path("results/hpatches"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    run(**vars(parser.parse_args()))
