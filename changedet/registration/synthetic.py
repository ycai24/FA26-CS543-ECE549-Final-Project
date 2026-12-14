"""Step 7: evaluate fixed registration settings on the synthetic sweeps."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..datasets import SynthDataset
from ..geometry import corner_error
from .compare import grid_error, render_row
from ._methods import METHODS

SPLITS = ("tune", "validation")


def run(data, out):
    datasets = {split: SynthDataset(data / split) for split in SPLITS}
    manifests = {
        split: json.loads((data / split / "manifest.json").read_text())
        for split in SPLITS
    }
    if set(manifests["tune"]["sources"]) & set(manifests["validation"]["sources"]):
        raise ValueError("Overlapping source splits")
    for split, ds in datasets.items():
        m = manifests[split]
        expected = {
            (name, f"{i:04d}") for name in m["sets"] for i in range(m["n_pairs"])
        }
        if {(p.parent.name, p.name) for p in ds.items} != expected:
            raise ValueError(f"Incomplete split: {split}")
    out.mkdir(parents=True, exist_ok=False)
    metrics = out / "metrics"
    metrics.mkdir()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    settings = dict(
        opencv=cv2.__version__,
        threads=1,
        seed=0,
        methods={m: f"{fn.__module__}:{fn.__name__}" for m, fn in METHODS.items()},
        manifests=manifests,
    )
    (metrics / "config.json").write_text(json.dumps(settings, indent=2))
    names = list(METHODS)
    with (metrics / "per_pair.csv").open("x", newline="") as f:
        writer = None
        for split, ds in datasets.items():
            for i, s in enumerate(ds):
                if not i:
                    print(split, len(ds), flush=True)
                    # Warm up each implementation before recording wall times.
                    for fn in METHODS.values():
                        fn(s.ref, s.tgt)
                panels = {}
                factor = s.meta["factor"]
                path = out / "comparisons" / split / factor / f"{s.set}_{s.pid}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                # Rotate timing order. Rendering, geometry and I/O are outside timers.
                order = i % len(names)
                for name in names[order:] + names[:order]:
                    start = perf_counter()
                    H, info = METHODS[name](s.ref, s.tgt)
                    elapsed = perf_counter() - start
                    error = corner_error(H, s.H_gt, *s.tgt.shape[1::-1])
                    row = dict(
                        split=split,
                        factor=factor,
                        level=s.meta["levels"].get(factor, ""),
                        condition=s.set,
                        pid=s.pid,
                        source=s.meta["source"],
                        change=s.meta["change_type"],
                        method=name,
                        corner_err=error,
                        grid_px=grid_error(H, s),
                        reg_time_s=elapsed,
                        status=info["status"],
                        matches=info["matches"],
                        inliers=info["inliers"],
                        comparison=path.relative_to(out).as_posix(),
                        **s.meta["levels"],
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    panels[name] = render_row(s, H, name.replace("_", " "), error)
                image = np.vstack([panels[m] for m in names])
                if not cv2.imwrite(
                    str(path),
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85],
                ):
                    raise OSError(path)
                if (i + 1) % 25 == 0:
                    f.flush()
                    print(split, i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/synth"))
    parser.add_argument("--out", type=Path, default=Path("results/synthetic"))
    run(**vars(parser.parse_args()))
