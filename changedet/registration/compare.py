"""Run both fixed baselines on PolyHaven50 and render the exact estimates scored."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..datasets import HPatchesDataset
from ..evaluate import write_results
from ..geometry import apply_h, corner_error, warp_to_ref
from ..metrics import registration_summary
from ._methods import BASELINES as METHODS
from .visualize import difference, save_rgb


def grid_error(H, sample):
    """Mean projection error on a 21x17 target grid visible in the true reference."""
    if H is None:
        return float("inf")
    h, w = sample.tgt.shape[:2]
    y, x = np.mgrid[0 : h - 1 : 17j, 0 : w - 1 : 21j]
    points = np.column_stack([x.ravel(), y.ravel()])
    truth = apply_h(sample.H_gt, points)
    visible = ((truth >= 0) & (truth <= np.array(sample.ref.shape[1::-1]) - 1)).all(
        axis=1
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = apply_h(H, points[visible]) - truth[visible]
    if not delta.size or not np.isfinite(delta).all():
        return float("inf")
    return float(np.linalg.norm(delta, axis=1).mean())


def render_row(sample, H, method, error):
    """Keep all four panels at native resolution and mark missing coverage gray."""
    ref, tgt = sample.ref, sample.tgt
    h, w = ref.shape[:2]
    if H is None:
        aligned = np.full_like(ref, 180)
        diff = aligned.copy()
        for panel in (aligned, diff):
            cv2.putText(
                panel,
                "Registration failed",
                (30, h // 2),
                0,
                1,
                (40, 40, 40),
                2,
                cv2.LINE_AA,
            )
    else:
        aligned, valid = warp_to_ref(tgt, H, ref.shape)
        values = np.rint(difference(ref, aligned)).astype(np.uint8)
        diff = cv2.applyColorMap(values, cv2.COLORMAP_MAGMA)[:, :, ::-1]
        aligned[~valid] = 180
        diff[~valid] = 180
    row = np.full((h + 48, 4 * w, 3), 24, np.uint8)
    row[48:] = np.hstack([ref, tgt, aligned, diff])
    titles = [
        "Reference",
        "Target",
        f"{method.upper()} aligned   |   Corner error {error:.2f} px",
        "Absolute difference   |   0 - 255",
    ]
    for i, title in enumerate(titles):
        cv2.putText(
            row, title, (i * w + 14, 32), 0, 0.78, (235, 235, 235), 1, cv2.LINE_AA
        )
    return row


def run(data, out, sources):
    splits = {p.stem: p.parent.name for p in sources.glob("*/*.ppm")}
    ds = HPatchesDataset(data)
    if any(seq.name not in splits for seq in ds.seqs):
        raise ValueError("Missing scene in the tune/validation source split")
    if out.exists() and any(
        (out / d).exists()
        for d in (
            "metrics/raw/sift",
            "metrics/raw/orb",
            "comparisons/V",
            "comparisons/I",
        )
    ):
        raise FileExistsError("Choose a new output folder to preserve earlier runs")
    images = out / "comparisons"
    for group in ("V", "I"):
        (images / group).mkdir(parents=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    rows = {name: [] for name in METHODS}
    for i, s in enumerate(ds):
        panels = []
        group = "viewpoint" if s.meta["sequence"].startswith("v_") else "illumination"
        for method, register in METHODS.items():
            # Exclude I/O, scoring and rendering from registration runtime.
            start = perf_counter()
            H, info = register(s.ref, s.tgt)
            elapsed = perf_counter() - start
            error = corner_error(H, s.H_gt, *s.tgt.shape[1::-1])
            row = dict(
                pid=s.pid,
                set=group,
                group=group,
                split=splits[s.meta["sequence"]],
                target=s.meta["k"],
                corner_err=error,
                gt_grid_error_px=grid_error(H, s),
                reg_time_s=elapsed,
                reg_failed=H is None,
            )
            row.update({f"reg_{key}": value for key, value in info.items()})
            rows[method].append(row)
            panels.append(render_row(s, H, method, error))
        save_rgb(
            images / ("V" if group == "viewpoint" else "I") / f"{s.pid}.jpg",
            np.vstack(panels),
        )
        if (i + 1) % 25 == 0:
            print(f"{i+1}/{len(ds)} pairs", flush=True)
    for method, records in rows.items():
        summary = {}
        for group in ("illumination", "viewpoint", "all", "tune", "validation"):
            subset = [r for r in records if group in ("all", r["group"], r["split"])]
            if not subset:
                continue
            stats = registration_summary(
                [r["corner_err"] for r in subset], [r["reg_time_s"] for r in subset]
            )
            stats["median_gt_grid_px"] = float(
                np.median([r["gt_grid_error_px"] for r in subset])
            )
            summary[group] = dict(n=len(subset), registration=stats)
        config = dict(
            data=str(data),
            sources=str(sources),
            register=f"changedet.registration.{method}:register",
            opencv=cv2.__version__,
            threads=1,
            seed=0,
            ratio=0.75,
            ransac_px=3.0,
            nfeatures=0 if method == "sift" else 3000,
        )
        write_results(out / "metrics" / "raw" / method, records, summary, {}, config)
    plot_results(out)


def plot_results(out):
    """Plot the two sets separately so exposure-only pairs cannot hide rotation errors."""
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), layout="constrained")
    fig.suptitle("PolyHaven50  /  Registration accuracy and runtime", fontsize=18)
    for method, color in zip(METHODS, ["#006b80", "#c65324"]):
        with (out / "metrics" / "raw" / method / "per_pair.csv").open() as handle:
            records = list(csv.DictReader(handle))
        for row, group in enumerate(["viewpoint", "illumination"]):
            data = [r for r in records if r["group"] == group]
            steps = sorted({int(r["target"]) for r in data})
            if not steps:
                continue
            errors = np.array([float(r["corner_err"]) for r in data])
            times = np.array([float(r["reg_time_s"]) * 1000 for r in data])
            target = np.array([int(r["target"]) for r in data])
            style = dict(label=method.upper(), color=color, marker="o", linewidth=2)
            a, b, c = axes[row]
            # PolyHaven50 frame order follows the exposure and rotation schedule.
            labels = (
                ["5", "10", "15", "20", "25"]
                if row == 0
                else ["-1", "+1", "-2", "+2", "-3"]
            )
            for ax, values, fn in [(a, errors, np.median), (c, times, np.mean)]:
                ax.plot(steps, [fn(values[target == k]) for k in steps], **style)
                ax.set_xticks(steps, [labels[k - 2] for k in steps])
                ax.set_xlabel(
                    "Absolute yaw (degrees)" if row == 0 else "Exposure change (EV)"
                )
            thresholds = [1, 3, 5, 10]
            b.plot(
                thresholds, [100 * np.mean(errors <= t) for t in thresholds], **style
            )
            b.set(
                xticks=thresholds, ylim=(0, 105), xlabel="Corner error threshold (px)"
            )
            a.set_ylabel(group.title() + f"  (n={len(data)})", fontweight="bold")
    for row in axes:
        for ax, title in zip(
            row,
            [
                "Median corner error (px)",
                "Success rate (%)",
                "Mean registration time (ms)",
            ],
        ):
            ax.set_title(title)
            if ax is not row[1]:
                ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 1].legend(loc="lower right")
    (out / "plots").mkdir(exist_ok=True)
    fig.savefig(out / "plots" / "summary.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/polyhaven50"))
    parser.add_argument("--sources", type=Path, default=Path("data/synth/sources"))
    parser.add_argument("--out", type=Path, default=Path("results/polyhaven50"))
    args = parser.parse_args()
    run(args.data, args.out, args.sources)
