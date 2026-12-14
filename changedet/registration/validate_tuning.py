"""Compare frozen candidates with defaults on the reserved PolyHaven50 scenes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..geometry import corner_error
from ..metrics import registration_summary
from .compare import METHODS, grid_error, render_row
from .tune import BASE, cases, rank, sample_for, save_csv


def validate(root, out):
    tuned = json.loads((out / "candidates.json").read_text())
    validation = cases(root, "validation")
    folder = out / "comparisons"
    folder.mkdir()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    settings = {"baseline": BASE, "candidate": tuned}
    records = []
    # Warm both paths, then alternate the timing order on consecutive pairs.
    warm = sample_for(root, validation[0])
    for method, fn in METHODS.items():
        for params in settings.values():
            fn(warm.ref, warm.tgt, **params[method])
    for i, r in enumerate(validation):
        sample = sample_for(root, r)
        panels = {}
        for method, fn in METHODS.items():
            for label in list(settings)[:: (-1 if i % 2 else 1)]:
                params = settings[label][method]
                start = perf_counter()
                H, info = fn(sample.ref, sample.tgt, **params)
                elapsed = perf_counter() - start
                err = corner_error(H, sample.H_gt, *sample.tgt.shape[1::-1])
                records.append(
                    dict(
                        **r,
                        method=method,
                        setting=label,
                        **params,
                        corner_err=err,
                        grid_px=grid_error(H, sample),
                        reg_time_s=elapsed,
                        status=info["status"],
                        matches=info["matches"],
                        inliers=info["inliers"],
                    )
                )
                panels[method, label] = render_row(sample, H, f"{method} {label}", err)
        image = np.vstack([panels[m, l] for m in METHODS for l in settings])
        path = folder / ("_".join(r["group"]))
        path.mkdir(exist_ok=True)
        if not cv2.imwrite(
            str(path / (r["pid"] + ".jpg")),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 84],
        ):
            raise OSError(path)
        if (i + 1) % 25 == 0:
            print(i + 1, "/ 290", flush=True)
    save_csv(out / "validation.csv", records)
    summary = []
    chosen = {}
    for method in METHODS:
        overall = []
        for label in settings:
            batch = [
                r for r in records if r["method"] == method and r["setting"] == label
            ]
            for group in ("all", "V", "I", "C", "VI", "VC", "VIC", "yaw25"):
                subset = [
                    r
                    for r in batch
                    if group in ("all", r["group"])
                    or (group == "yaw25" and r["yaw_abs"] == "25")
                ]
                errors = [r["corner_err"] for r in subset]
                stats = registration_summary(errors, [r["reg_time_s"] for r in subset])
                row = dict(
                    method=method,
                    setting=label,
                    group=group,
                    **settings[label][method],
                    **stats,
                    passed5=sum(e <= 5 for e in errors),
                    median_grid_px=float(np.median([r["grid_px"] for r in subset])),
                )
                summary.append(row)
                if group == "all":
                    overall.append(row)
                    print(row, flush=True)
        # Retain the default on a tie or a regression. No further search on validation.
        winner = min(overall, key=rank)
        chosen[method] = settings[winner["setting"]][method]
    save_csv(out / "summary.csv", summary)
    (out / "selected.json").write_text(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/tuning"))
    validate(Path.cwd(), parser.parse_args().out)
