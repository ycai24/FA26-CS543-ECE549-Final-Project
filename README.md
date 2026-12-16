# ECE 549 final project: classical change detection

Shared code for the team: the synthetic benchmark, dataset loaders, evaluation
harness and plots. Registration and change-detection methods plug into it.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # ~10 s, should be all green
```

Keep `data/` and `results/` out of git and out of OneDrive/iCloud folders. They are large
and can be regenerated.

## Conventions (read before writing code)

* **Images** are RGB `uint8`, shape `H x W x 3`. OpenCV loads BGR, so convert.
* **Pixel coordinates** follow OpenCV: `x` = column, `y` = row, 0-based.
* **Every homography maps TARGET pixels to REFERENCE pixels.** This is what
  `cv2.findHomography(tgt_pts, ref_pts, ...)` returns. Align with
  `changedet.geometry.warp_to_ref(tgt, H, ref.shape)`.
  * OpenCV's `findTransformECC(template=ref, input=tgt)` uses the opposite direction:
    its warp matrix is `inv(H)`.
* Pixels outside the warped target's footprint are zero and must not be scored.

## Plugging in your method

| Who | Where | Function signature |
|---|---|---|
| Registration (Yuting, Shaun) | `changedet/registration/<name>.py` | `register(ref, tgt) -> (H or None, info: dict)` |
| Change detection (Yvonne) | `changedet/change/<name>.py` | `change_map(ref, aligned, valid) -> float H x W` |

The full contracts are in the docstrings of `changedet/registration/__init__.py` and
`changedet/change/__init__.py`. The reference implementations
(`registration/reference.py`: identity, SIFT+RANSAC; `change/reference.py`: absolute
difference) exist only to test the harness.

## Synthetic benchmark

```bash
python -m changedet.synth --out data/synth/v0 --n 10            # ~10 s, ~210 MB
python -m changedet.synth --out data/synth/tune --n 20 --seed 1 --src-dir <other photos>
```

Each pair gets an object **added**, **removed**, or **no change** (10% of pairs). It is
then rendered in every *set*. Sweeps vary one factor from the base setting
(viewpoint 16 px, noise σ 2, everything else off) and keep the scene and every random
direction fixed, so only the magnitude changes along a sweep.

| Factor | Levels | Meaning |
|---|---|---|
| `viewpoint` | 0, 8, 16, 32, 64, 96 | max displacement of each image corner (px) |
| `noise` | 0, 5, 10, 20, 30 | Gaussian σ in 8-bit units |
| `blur` | 0, 1, 2, 3, 5 | Gaussian σ (px), target only |
| `illum` | 0 – 1 | gain ±40%, gamma 2^±0.6, shading ramp ±50% at 1.0 |
| `shadow` | 0, 0.2, 0.4, 0.6 | fraction of light removed in a soft cast shadow (not a change) |
| `occlusion` | 0, 0.05, 0.1, 0.2 | occluder area as a fraction of the image |
| `mixed` | random | all factors drawn at random |

Files per pair, in `data/synth/v0/<set>/<pair id>/`:

| File | Contents |
|---|---|
| `ref.png`, `tgt.png` | the image pair |
| `H_gt.npy` | ground-truth homography (target → reference) |
| `mask_gt.png` | changed pixels, in the reference frame |
| `valid.png` | reference pixels visible in the target |
| `meta.json` | factor levels, change type, sources, per-object contrast |

**Team decisions baked in (change them if you disagree):**

* **Occluders:** pixels hidden by an occluder are excluded from scoring by default. Use
  `--occluder change` to label them as change instead.
* **Shadows and lighting:** these are never labeled as change. That is the point:
  they produce false positives.
* **Source images:** the default photos are scikit-image samples, which are fine for
  testing. For real results, use a larger freely licensed photo set via `--src-dir`.
  Don't use HPatches images, since thresholds tuned on synthetic data would leak into
  the HPatches test. Tune on a benchmark generated with a different `--seed`/`--src-dir`.

## Evaluation

```bash
# end to end with your methods
python -m changedet.evaluate --data data/synth/v0 \
    --register changedet.registration.<module>:<function> \
    --change changedet.change.<module>:<function> --out results/<run name>

# oracle alignment: change detection with the true homography
python -m changedet.evaluate --data data/synth/v0 --register oracle --change absdiff --out results/oracle_absdiff

# controlled misalignment: true homography pushed off by exactly 0/1/2/4/8 px
python -m changedet.evaluate --data data/synth/v0 --sets viewpoint_16 --perturb 0,1,2,4,8 \
    --change absdiff --out results/misalign_absdiff

# registration only on HPatches (expects data/hpatches-sequences-release; --sets i or v)
python -m changedet.evaluate --dataset hpatches --data data/hpatches-sequences-release --register sift --out results/hpatches_sift

# compare runs in one set of figures
python -m changedet.plots results/oracle_absdiff results/sift_absdiff --labels "Oracle,SIFT" --out results/compare
```

Each run writes these files:

| File | Contents |
|---|---|
| `per_pair.csv` | one row per pair: corner error, timings, your `info` fields, per-pair P/R/F1/IoU |
| `summary.json` | per set: registration results, change-detection results |
| `pr_curves.json` | precision-recall curves |
| `plots/` | figures |

`summary.json` reports registration as success rate at 1/3/5/10 px, the median corner
error and the number of failures. It reports change detection as AP, best F1,
P/R/F1/IoU at the threshold rule, the mean runtime and the overlap coverage.

**Scoring rules:**

* Change detection is scored on the ground-truth valid region.
* Pixels the estimated warp doesn't cover count as "not detected", and a failed
  registration (`None`) detects nothing.
* `--threshold otsu` (the default) applies a fixed rule to each image. A number gives a
  threshold tuned on separate data.
* `best_f1` picks its threshold on the test data, so it is optimistic. Report it only
  next to the fixed-rule F1.

## Datasets

* **HPatches** (registration): get `hpatches-sequences-release` from the HPatches project
  (github.com/hpatches/hpatches-dataset) and unpack it into `data/`.
* **VL-CMU-CD** (real change masks): a manifest loader and binary-mirror preparation script are now available; see the full-project workflow below.

## Status

The original benchmark infrastructure and baseline methods are retained. The local
completion branch adds fallback/ECC, illumination preprocessing, four change maps,
mask cleanup, connected-region metrics, real-data loading, reproducible experiments
and report generation. See `docs/IMPLEMENTATION_NOTES.md` for edits to existing
team code and `docs/CONTRIBUTIONS.md` for session provenance.

## Registration improvements (Shaun)

Two new methods retain the existing `register(ref, tgt) -> (H, info)` interface:

* `changedet.registration.cascade:register` first tries the frozen tuned ORB
  initializer. It falls back to SIFT if there is no model, fewer than 20 inliers,
  an inlier ratio below 0.25, or fitted mean reprojection error above 3 px. Both
  initializers must pass these gates; otherwise the result is an explicit failure.
* `changedet.registration.ecc:register` refines that cascade estimate using ECC.
  ECC receives the inverse homography and an initial-overlap mask in target
  coordinates. Nonconvergence, invalid warps, excessive corner motion (over 10 px),
  and lost coverage retain the feature estimate. An update must improve grayscale
  correlation on the same common pixels by more than 0.0001. The default is 100
  iterations with epsilon 0.00001. Feature inlier counts describe the initializer;
  ECC does not create or reclassify feature correspondences.

These are initial, configurable safeguards, not settings established to be optimal.
Image correlation is not ground-truth geometric accuracy. Changes, parallax and
repeated texture can still produce bad alignment, and a strong-looking ORB model
can pass the gates without triggering SIFT. Measure regressions as well as gains.

The existing fixed three-method experiments keep SIFT, ORB and tuned ORB only.
Use the separate five-method runner for an ablation of the additions:

```bash
# Small integration check, not a final scientific benchmark:
python -m changedet.synth --out data/synth/smoke --n 2 --sets viewpoint,blur,illum
python -m changedet.registration.benchmark_improvements \
    --data data/synth/smoke --out results/registration_smoke --change absdiff

# Final registration evaluation on HPatches, after freezing development choices:
python -m changedet.registration.benchmark_improvements --dataset hpatches \
    --data data/hpatches-sequences-release --out results/hpatches_improvements

# Inspect a single pair; also accepts --method cascade:
python -m changedet.registration.visualize --ref ref.png --tgt tgt.png \
    --method cascade_ecc --out results/pair_cascade_ecc
```

Each method writes `per_pair.csv`, `summary.json` and `pr_curves.json`. A shared
`comparison.csv` reports registration success rates, median corner error, failure
counts, runtime, fallback counts and accepted ECC updates. Optional `--change`
uses the existing evaluator for downstream detection metrics. Existing plotting
commands can visualize the per-method folders. Keep data and generated results
outside Git; use held-out scenes for final conclusions.


## Complete project workflow

Run commands from the repository root in an activated Python environment. The
original setup command `python -m pip install -e ".[dev]"` installs the project;
`requirements-tested.txt` records the direct dependency versions used locally.

### 1. Prepare the datasets

```bash
# 50 pinned CC0 HDR assets, rendered to perspective photos; disjoint 25/25 pools.
# Generates 12 development scenes and 24 test scenes with 30 variants each.
python -m tools.prepare_polyhaven

# Full native-resolution HPatches image sequences:
python -m tools.prepare_data hpatches --root data

# Binary VL-CMU-CD research mirror, then explicit image/label/validity manifest:
python -m tools.prepare_data vlcmu --root data
python -m tools.prepare_data manifest --root data/VL-CMU-CD-binary255
```

Sources, revisions, licenses and evaluation restrictions are described in
`docs/DATA_AND_PROTOCOL.md`. Downloaded archives may be deleted after verified
extraction to save space. Source images, datasets and run outputs stay outside Git.

### 2. Run the experiments

```bash
# Select thresholds on development only; evaluate oracle, estimated alignment,
# cleanup and controlled misalignment on held-out synthetic data.
python -m changedet.experiments synthetic \
    --data data/final_polyhaven --out results/final_polyhaven

# Evaluate SIFT, ORB, tuned ORB, fallback and fallback+ECC on all 580 pairs.
python -m changedet.registration.benchmark_improvements --dataset hpatches \
    --data data/hpatches-sequences-release --out results/hpatches_complete

# Transfer the frozen synthetic-development detector/threshold to all 429 test pairs.
python -m changedet.experiments real --data data/VL-CMU-CD-binary255 \
    --out results/final_real --settings results/final_polyhaven/frozen_settings.json

# Create report tables and figures from completed, saved measurements.
python -m changedet.reporting
```

The synthetic experiment resumes completed compatible runs; change the output
folder for a different dataset, protocol or implementation. Never reuse a prior
output folder after modifying a detector. `comparison.csv` gives pooled metrics;
per-run `summary.json` gives per-condition metrics and `per_pair.csv` retains all
sample-level evidence. PR/AP refer to raw scores even when the fixed-threshold
mask has cleanup. Region F1 matches connected regions at IoU 0.5, not semantic
object instances. Timing fields separate registration, warping and detection plus
cleanup; pipeline compute time excludes disk I/O and metric computation.

### 3. Run the pipeline on your own pair

```bash
python -m changedet.pipeline --ref reference.png --tgt target.png \
    --registration cascade_ecc --detector normalized --threshold 0.12 \
    --out results/my_pair
```

Use the threshold actually saved in your `frozen_settings.json`; 0.12 is the value
selected in this session's larger development benchmark. This command saves the
alignment, homography, valid mask, fixed-scale score map, binary change mask,
overlay and diagnostics. A failed alignment is explicit and does not fabricate an
aligned image. Use `--no-cleanup` for a mask ablation. Other detectors are
`absdiff`, `ssim`, and `gradient`; other registration methods are `sift`, `orb`,
`orb_tuned`, `cascade`, and `preprocessed_cascade_ecc`.

### 4. Review and report

```bash
python -m pytest -q
```

The report lives in `report/main.tex`; upload that folder to Overleaf after
running `changedet.reporting`. Inspect success and failure examples and report
regressions as well as gains. A single homography cannot align arbitrary parallax,
and intensity/edge changes are not equivalent to semantic object changes.
Individual contribution wording remains for the team to confirm; the implementation
log distinguishes inherited code from new session work and records AI assistance.


## Nearby-box localization extension

The pair pipeline now also writes `boxes.png` and `boxes.json`. Each connected
predicted mask component (minimum area 64 pixels by default) gets a tight box.
`--box-gap 8` merges groups whose original box edges are at most eight pixels
apart, using Euclidean distance. This is a configurable starting value, not a
calibrated optimum. Coordinates are `[x1,y1,x2,y2]` on the reference grid, with
exclusive upper bounds.

Grouping is transitive: if A is close to B and B to C, all three are grouped.
Enclosing rectangles are computed after the original proximity graph is built;
the newly filled background of an enclosing rectangle cannot recruit another
box. Distinct nearby objects can still merge, so choose the gap on development
images and evaluate localization with one-to-one box IoU matching. Helpers in
`changedet.change.boxes` provide box IoU and TP/FP/FN counts.

This stage does not fill or modify the pixel mask. The existing report's pixel
and connected-region metrics describe the earlier mask experiments; they are
not box-localization scores. No new full-test box evaluation or claim of better
F1 has been made. `box_time_s` records the extra inference cost in pair outputs.


The pair pipeline also saves `outlines.png` and `outlines.json` for an irregular
alternative: union the original rectangles and connect close fragments with
narrow bridges (`--bridge-width 3`). This follows a stepped boundary instead of
filling the entire enclosing rectangle. Contour rings preserve holes and retain
original group membership. These localization outlines do not alter `mask.png`
or the reported pixel F1; their gap and bridge width still need development-set
calibration before claiming improved localization accuracy.


### Experimental real-pair false-positive refinement

An optional prototype uses SSIM, stronger morphology, and HSV vegetation
suppression. It assumes an already-aligned pair and is separate from frozen
experiments. Reproduce the inspected first real test example with:

```bash
python tools/refine_real_example.py --data data/VL-CMU-CD-binary255 --out results/real_refinement_example --suppress-vegetation
```

This example improved pixel F1 from .446 to .601 with 79% fewer false positives,
but recall dropped from .808 to .591. Settings were inspected on this test pair;
these are exploratory results, not a new held-out benchmark. Vegetation
suppression can hide genuine changes and is disabled unless explicitly enabled.
See implementation notes for limitations and exact settings.
