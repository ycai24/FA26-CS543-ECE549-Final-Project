"""Step 9. Compare saved registration trials without fitting on HPatches."""

import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

from .synthetic_report import LABELS, deduplicate, summarize
from .tune import save_csv

ROOT = Path("results")
OUT = ROOT / "final_analysis"
NAMES = ("PolyHaven50", "Synthetic", "HPatches")
COLORS = ("#00796b", "#63558d", "#cd500e")


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def datasets():
    # Step 5 has no tuned ORB. Step 6 measured all settings on identical pairs.
    poly = read("tuning/validation.csv")
    poly = [r for r in poly if r["setting"] == "baseline" or r["method"] == "orb"]
    for r in poly:
        if r["setting"] == "candidate":
            r["method"] = "orb_tuned"
    full = read("polyhaven50/metrics/combined.csv")
    for r in full:
        r["grid_px"] = r["gt_grid_error_px"]
    if {r["pid"] for r in full if r["split"] == "validation"} != {
        r["pid"] for r in poly
    }:
        raise ValueError("PolyHaven validation split changed")

    synth = read("synthetic/metrics/per_pair.csv")
    hashes = {}
    for r in synth:
        folder = Path("data/synth") / r["split"] / r["condition"] / r["pid"]
        if folder not in hashes:
            digest = hashlib.sha256()
            for name in ("ref.png", "tgt.png", "H_gt.npy"):
                digest.update((folder / name).read_bytes())
            hashes[folder] = digest.hexdigest()
        r["digest"] = hashes[folder]
        r["group"] = r["factor"]
        r["pid"] = str(folder)
    val = [r for r in synth if r["split"] == "validation"]
    hp = read("hpatches/metrics/per_pair.csv")
    main = [poly, deduplicate(val), hp]
    extra = [
        ("PolyHaven50 full baselines", full),
        ("Synthetic pooled unique", deduplicate(synth)),
        ("Synthetic validation raw", val),
    ]
    # Retain shared controls within individual factor sweeps only.
    groups = []
    for name, rows in zip(NAMES, (poly, val, hp)):
        for group in sorted({r["group"] for r in rows}):
            groups.append(
                (name + " / " + group, [r for r in rows if r["group"] == group])
            )
    groups.append(
        ("PolyHaven50 / yaw25", [r for r in poly if float(r["yaw_abs"]) == 25])
    )
    groups.sort(key=lambda item: NAMES.index(item[0].split(" / ")[0]))
    return main, extra, groups


def grid_pass(r):
    """Score a pair by its mean error across ground-truth-visible grid points."""
    return r["status"] == "ok" and 0 <= float(r["grid_px"]) <= 5


def paired(name, rows, n, metric="corner"):
    """Count both directions of change at the same five-pixel cutoff."""
    pairs = {}
    for r in rows:
        pair = pairs.setdefault(r["pid"], {})
        if r["method"] in pair:
            raise ValueError("Repeated trial")
        pair[r["method"]] = (
            grid_pass(r) if metric == "grid" else float(r["corner_err"]) <= 5
        )
    if len(pairs) != n or any(p.keys() != LABELS.keys() for p in pairs.values()):
        raise ValueError(f"Incomplete method coverage for {name}")
    gain = sum(p["orb_tuned"] and not p["orb"] for p in pairs.values())
    loss = sum(p["orb"] and not p["orb_tuned"] for p in pairs.values())
    return dict(
        dataset=name,
        metric=metric,
        n=n,
        gained=gain,
        lost=loss,
        net=gain - loss,
        delta_pp=100 * (gain - loss) / n,
    )


def stats(name, rows):
    for method in LABELS:
        batch = [r for r in rows if r["method"] == method]
        if not batch:
            continue
        # Separate missing matrices from inaccurate estimates.
        misses = [
            r for r in batch if r["status"] == "ok" and float(r["corner_err"]) > 5
        ]
        missing = sum(r["status"] != "ok" for r in batch)
        metrics = summarize(batch)
        # Keep missing homographies in both denominators.
        grid_count = sum(map(grid_pass, batch))
        grid_only = sum(map(grid_pass, misses))
        corner_only = sum(
            float(r["corner_err"]) <= 5 and not grid_pass(r) for r in batch
        )
        if grid_count - metrics["passed5"] != grid_only - corner_only:
            raise ValueError("Inconsistent paired outcomes")
        if len(misses) + missing + metrics["passed5"] != len(batch):
            raise ValueError("Inconsistent failure flags")
        yield dict(
            dataset=name,
            method=method,
            **metrics,
            median_ms=1000 * np.median([float(r["reg_time_s"]) for r in batch]),
            no_model=missing,
            over5_with_model=len(misses),
            over5_but_grid_le5=grid_only,
            corner_only=corner_only,
            grid_passed5=grid_count,
            grid_success_5px=grid_count / len(batch),
            grid_minus_corner_pp=100 * (grid_only - corner_only) / len(batch),
        )


def plot(summary, groups):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.7))
    for ax, (metric, title, scale) in zip(
        axes,
        [
            ("success@5px", "Corner success (%)", 100),
            ("grid_success_5px", "Visible grid success (%)", 100),
            ("median_corner_err", "Median corner error (px)", 1),
            ("median_ms", "Median runtime (ms, log scale)", 1),
        ],
    ):
        for j, (m, label) in enumerate(LABELS.items()):
            values = [r[metric] * scale for r in summary if r["method"] == m]
            bars = ax.barh(
                np.arange(3) + (j - 1) * 0.25,
                values,
                0.21,
                color=COLORS[j],
                label=label,
            )
            ax.bar_label(
                bars,
                fmt="%.2f" if scale == 1 and metric != "median_ms" else "%.1f",
                padding=4,
                fontsize=9,
            )
        ax.set_yticks(range(3), NAMES if ax == axes[0] else [""] * 3)
        ax.invert_yaxis()
        ax.set_title(title, pad=15)
        if metric == "median_ms":
            ax.set_xscale("log")
            ax.set_xlim(10, 4500)
        elif scale == 100:
            ax.set_xlim(0, 125)
            ax.set_xticks([0, 25, 50, 75, 100])
        else:
            ax.set_xlim(0, ax.get_xlim()[1] * 1.14)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False
    )
    fig.suptitle("Registration   /   Mean error ≤ 5 px per pair", fontsize=17)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    fig.savefig(OUT / "overview.png", dpi=160)
    plt.close(fig)

    names = list(dict.fromkeys(r["dataset"] for r in groups))
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), sharey=True)
    for ax, key, title in zip(
        axes, ("success@5px", "grid_success_5px"), ("Corner", "Visible grid")
    ):
        values = np.array([100 * r[key] for r in groups]).reshape(-1, len(LABELS))
        ax.imshow(values, cmap="BuGn", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(3), LABELS.values())
        ax.xaxis.tick_top()
        for (i, j), v in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{v:.1f}%",
                ha="center",
                va="center",
                color="white" if v > 65 else "#112735",
            )
        ax.set_title(f"{title} success at 5 px", pad=20, fontsize=16)
    axes[0].set_yticks(
        range(len(names)),
        [f"{name}  (n={r['n']})" for name, r in zip(names, groups[::3])],
    )
    fig.tight_layout()
    fig.savefig(OUT / "conditions.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    main_sets, extra, groups = datasets()
    comparisons = [
        paired(name, rows, n, metric)
        for name, rows, n in zip(NAMES, main_sets, (290, 130, 580))
        for metric in ("corner", "grid")
    ]
    summary = [s for name, rows in zip(NAMES, main_sets) for s in stats(name, rows)]
    breakdown = [s for name, rows in groups for s in stats(name, rows)]
    save_csv(OUT / "summary.csv", summary)
    save_csv(OUT / "conditions.csv", breakdown)
    save_csv(
        OUT / "supplement.csv", [s for name, rows in extra for s in stats(name, rows)]
    )
    save_csv(OUT / "orb_changes.csv", comparisons)
    save_csv(
        OUT / "misses.csv",
        [
            dict(
                dataset=name,
                pid=r["pid"],
                method=r["method"],
                group=r["group"],
                corner_pass=float(r["corner_err"]) <= 5,
                grid_pass=grid_pass(r),
                reason=(
                    r["status"]
                    if r["status"] != "ok"
                    else (
                        "both_over_5px"
                        if float(r["corner_err"]) > 5 and not grid_pass(r)
                        else "grid_over_5px" if not grid_pass(r) else "corner_over_5px"
                    )
                ),
                corner_px=r["corner_err"],
                grid_px=r["grid_px"],
                matches=r["matches"],
                inliers=r["inliers"],
            )
            for name, rows in zip(NAMES, main_sets)
            for r in rows
            if float(r["corner_err"]) > 5 or not grid_pass(r)
        ],
    )
    plot(summary, breakdown)
    with ZipFile(OUT / "step9.zip", "w", compression=8) as z:
        for f in sorted(OUT.iterdir()):
            if f.suffix in (".csv", ".png"):
                z.write(f, f.name)


if __name__ == "__main__":
    main()
