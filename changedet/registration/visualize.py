"""Run a registration method on a pair and save alignment diagnostics.

Example:
    python -m changedet.registration.visualize --ref ref.png --tgt tgt.png \
        --method sift --out results/pair_sift

Pixel differences measure appearance, not ground-truth registration accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..geometry import corner_error, warp_to_ref
from ._methods import ALL_METHODS as METHODS


def read_rgb(path: str | Path) -> np.ndarray:
    """Load an image and convert OpenCV's BGR channels to the repo's RGB format."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path, image: np.ndarray) -> None:
    """Write RGB output without swapping the displayed colors."""
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Cannot write image: {path}")


def difference(ref: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Mean absolute RGB difference, in the original 0–255 intensity units."""
    return np.abs(ref.astype(np.float32) - image.astype(np.float32)).mean(axis=2)


def draw_comparison_row(axes, ref, tgt, aligned=None, valid=None, label=""):
    """Draw exactly four panels; missing coverage is gray, never a difference.

    A single fixed 0–255 difference scale is used for every image and method.
    Failed registrations show explicit failure panels instead of an identity warp.
    """
    axes[0].imshow(ref)
    axes[0].set_title("Reference")
    axes[1].imshow(tgt)
    axes[1].set_title("Target")
    axes[2].set_title(f"{label} aligned")
    axes[3].set_title("|Aligned - reference| (0–255)")
    if aligned is None:
        for axis in axes[2:]:
            axis.text(
                0.5,
                0.5,
                "Registration failed",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    else:
        import matplotlib.pyplot as plt

        # Display unobserved reference pixels in gray in BOTH output panels.
        display = aligned.copy()
        display[~valid] = 180
        axes[2].imshow(display)
        cmap = plt.get_cmap("magma").with_extremes(bad="0.7")
        values = np.ma.array(difference(ref, aligned), mask=~valid)
        axes[3].imshow(values, cmap=cmap, vmin=0, vmax=255)
    for axis in axes:
        axis.axis("off")


def run_pair(ref, tgt, out, method="sift", H_gt=None, score_mask=None):
    """Save a pair report; optional score_mask excludes known changes/occlusion.

    A before/after MAE comparison is available only for equal-sized inputs and
    uses the same valid pixels in both images. Neither image is resized.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    register = METHODS[method]
    start = perf_counter()
    H, info = register(ref, tgt)
    report = {"method": method, "runtime_s": perf_counter() - start, **info}
    if score_mask is not None and score_mask.shape != ref.shape[:2]:
        raise ValueError("score_mask must have the reference image dimensions")

    save_rgb(out / "ref.png", ref)
    save_rgb(out / "tgt.png", tgt)
    # Failed registration is an explicit report, not an identity alignment.
    if H is None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
        draw_comparison_row(axes, ref, tgt, label=method.upper())
        fig.savefig(out / "comparison.png", dpi=140)
        plt.close(fig)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        return report

    aligned, valid = warp_to_ref(tgt, H, ref.shape)
    region = valid if score_mask is None else valid & score_mask.astype(bool)
    diff_after = difference(ref, aligned)
    same_size = ref.shape == tgt.shape
    diff_before = difference(ref, tgt) if same_size else None
    report.update(
        overlap_fraction=float(valid.mean()),
        scored_pixels=int(region.sum()),
        mae_before=(
            float(diff_before[region].mean()) if same_size and region.any() else None
        ),
        mae_after=float(diff_after[region].mean()) if region.any() else None,
    )
    if H_gt is not None:
        error = corner_error(H, H_gt, tgt.shape[1], tgt.shape[0])
        report["corner_error_px"] = error if np.isfinite(error) else None

    overlay = ref.copy()
    overlay[valid] = cv2.addWeighted(ref, 0.5, aligned, 0.5, 0)[valid]
    save_rgb(out / "ref.png", ref)
    save_rgb(out / "tgt.png", tgt)
    save_rgb(out / "aligned.png", aligned)
    save_rgb(out / "overlay.png", overlay)
    cv2.imwrite(str(out / "valid.png"), valid.astype(np.uint8) * 255)
    np.save(out / "H.npy", H)

    # Fixed color limits make before/after differences visually comparable.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Keep standalone difference files, while the comparison has only 4 panels.
    cmap = plt.get_cmap("magma").with_extremes(bad="0.7")
    for values, filename in (
        (diff_before, "difference_before.png"),
        (diff_after, "difference_after.png"),
    ):
        if values is not None:
            plt.imsave(
                out / filename,
                np.ma.array(values, mask=~region),
                cmap=cmap,
                vmin=0,
                vmax=255,
            )
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
    draw_comparison_row(axes, ref, tgt, aligned, valid, method.upper())
    fig.suptitle(
        f"{method.upper()} | gray: no target coverage | brighter difference: larger RGB error"
    )
    fig.savefig(out / "comparison.png", dpi=140)
    plt.close(fig)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--tgt", required=True)
    parser.add_argument("--method", choices=tuple(METHODS), default="sift")
    parser.add_argument("--out", required=True)
    parser.add_argument("--h-gt", help="Optional target-to-reference .npy ground truth")
    parser.add_argument(
        "--score-mask", help="Optional reference-frame mask; nonzero pixels scored"
    )
    args = parser.parse_args()
    out = Path(args.out)
    # Never mix a failed rerun with images left over from an earlier success.
    if out.exists() and any(out.iterdir()):
        parser.error("Output directory must be empty; choose a new --out")
    mask = None
    if args.score_mask:
        mask = cv2.imread(args.score_mask, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            parser.error("Cannot read --score-mask")
        mask = mask > 0
    cv2.setRNGSeed(0)
    report = run_pair(
        read_rgb(args.ref),
        read_rgb(args.tgt),
        out,
        args.method,
        np.load(args.h_gt, allow_pickle=False) if args.h_gt else None,
        mask,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
