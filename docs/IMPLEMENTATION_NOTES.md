# Local project completion changes

Base: `78108da25fd513713a279c7a3ea10b4135c5d8e2` on the team's `main` branch.
All work is local on `shaun/registration-cascade-ecc`; no changes have been pushed.

## Existing files changed

- `README.md`: new method descriptions and reproducible commands.
- `changedet/metrics.py`: handle an entirely failed registration group without crashing; additional evaluation helpers are documented as they are added.
- `changedet/registration/_methods.py`: keep the original three-method registry and add a separate registry for new methods.
- `changedet/registration/visualize.py`: allow selecting the added registration methods.
- `tests/test_metrics.py`: regression tests for evaluator edge cases.

- `changedet/evaluate.py`: expose the added change-map registry, optional binary cleanup, region and projection metrics, warp/pipeline timing, and a measured-time registration cache. Existing pixel-scoring conventions are retained; new diagnostics are additive and cleanup is opt-in.
- `changedet/datasets.py`: dispatch real-pair manifests to a new loader module; the existing synthetic and HPatches loader bodies are preserved.
- `.gitignore`: exclude LaTeX build intermediates while retaining the report source, figures and PDF.
- `changedet/change/__init__.py`: update the interface documentation to distinguish continuous-score PR/AP from optional evaluator-level binary cleanup. No runtime code is changed in this file.

## Added implementations

- ORB-to-SIFT fallback and guarded ECC refinement.
- Registration comparison runner and tests.
- Fixed-scale normalized, SSIM and gradient change maps.
- Binary mask cleanup and shared input validation.
- Optional gamma/CLAHE preprocessing and registration ablation.

## Preserved teammate implementations

The original SIFT and ORB implementations, feature matching, synthetic generator, degradation functions, geometry helpers and original registration experiment scripts have not been rewritten. Dataset/result folders remain excluded from Git. Improvements must be compared with these baselines, not silently substituted for them.


## Completed additions and evaluation

New modules cover all four change maps (including the inherited absolute baseline), optional preprocessing and cleanup, cascade/ECC, complete pair inference, a real-data manifest/palette loader, region/projection metrics, reproducible experiment runners, data preparation and report generation. Added tests exercise genuine geometry, failure paths, no-change controls, preprocessing, label interpretation, mask validity and pipeline outputs.

Final measured artifacts:

- `results/final_polyhaven`: 360 development variants used only for threshold selection and 720 held-out variants used for detector, cleanup, alignment and misalignment comparisons. Source pools are 25/25 distinct CC0 assets, with 12/24 generated scene templates.
- `results/hpatches_complete`: five fixed registration methods on all 580 full-resolution pairs.
- `results/final_real`: native alignment plus six registration paths, with/without cleanup, on all 429 labeled test pairs from the binary-255 VL-CMU-CD mirror. Thresholds transfer from synthetic development data.
- `report/`: generated tables/figures and a compiled report draft. Findings include negative results and failure counts; individual contribution wording remains deferred at the user's request.

The new gradient map was re-evaluated after a numerical-roundoff fix established by an identical-image unit test. No test-label-based detector or threshold selection was performed. The inherited tuned ORB's original data provenance could not be independently verified because those artifacts are excluded from the original repository.

The original SIFT/ORB implementations, `_features.py`, synthetic generator, degradation, geometry and original registration-study scripts are unchanged. No GitHub push or remote update has been performed.


## Nearby-box grouping extension

Added `changedet/change/boxes.py` for tight component boxes, Euclidean edge-gap
merging on original boxes, box IoU and one-to-one localization counts. Extended
the session-authored pair pipeline to save `boxes.png` and `boxes.json` and expose
`--box-gap` (illustrative default 8 pixels). The grouping stage preserves the
pixel mask, so previous pixel F1 results remain valid. Tests cover nearby and
separate components, diagonal distance, transitive grouping, preventing enlarged
rectangles from recruiting unrelated detections, oversized-box penalties and
one-to-one matching. Calibration and held-out evaluation of localization scores
remain a separate future experiment; no improvement in F1 is claimed here.

Box-grouping checkpoint: all 115 tests passed. The updated pair command ran successfully; its pixel mask exactly matched the previous output. Source algorithms from teammates were not edited for this extension.


### Irregular localization outlines (December 15, 2026)

Added `irregular_regions` and pair-pipeline outputs `outlines.png` / `outlines.json`.
Instead of filling the enclosing rectangle, this representation unions the
original component rectangles and connects nearby members with narrow bridges.
A minimum spanning forest selects bridges using the same original-box Euclidean
proximity rule; outline rings preserve holes and group membership. Rings use
integer pixel-center coordinates. `--bridge-width 3` is the configurable starting
width, and `--box-gap 8` remains uncalibrated. These are localization shapes,
not an assertion of semantic object identity or improved segmentation.

The original predicted pixel mask and existing report metrics are unchanged.
The real pair rerun in `results/demo_outlines` reproduced the previous mask
exactly (3 groups, 3,844 predicted pixels). Tests cover stepped unions, nearby
diagonal bridging, distant groups, holes, invalid inputs, and pipeline outputs;
the complete suite passes: 119 tests. Implementation in this session was added
under Shaun's work with AI assistance. No commit or push was made.


### Exploratory real-example false-positive reduction (December 15, 2026)

At Shaun's request, tested changes on VL-CMU test pair `000_1_00_0` (the house,
trash and car example). Added optional experimental `changedet/change/seasonal.py`
and reproduction script `tools/refine_real_example.py`; no inherited registration
algorithm or frozen benchmark settings were changed. Session code is Shaun's
work with AI assistance. All 123 tests pass.

Compared brightness thresholds, SSIM, shift-tolerant local NCC, morphology, and
optional HSV vegetation suppression. The selected example settings use SSIM >=
0.4, green-candidate dilation 5, opening 5, closing 11, minimum area 256. Original
native normalized detector: TP=43866 FP=98574 FN=10412, P=.307961 R=.808173
F1=.445979. Selected refinement: TP=32105 FP=20435 FN=22173, P=.611058 R=.591492
F1=.601116 (79.27% fewer false-positive pixels). The vegetation heuristic can
hide genuine green-object/vegetation changes. Residual house/sky false positives
remain and large component rectangles can still group excessive background.

Both cascade/ECC and preprocessed cascade/ECC rejected registration on this
example. The exploratory comparison explicitly uses the dataset's existing
alignment. Predictions use RGB images and validity only; GT is used for scoring.
Settings were selected after inspecting this test example and its metrics, so
this is not independent held-out evidence and cannot replace the project-wide
benchmark results. Keep this example out of any future independent validation.
A record of all 28 compared configurations is saved in the example deliverable.
No report PDF or frozen experiment numbers changed; no commit or push made.


### Fixed-mask boxing experiment (December 15, 2026)

Kept detection fixed at Shaun's request and added standalone experimental
`changedet/change/localization.py` plus `tools/boxing_experiment.py`. No detector,
registration, cleanup, pixel threshold, existing pipeline default, frozen
benchmark, or report result was changed. New tests bring the suite to 128 passed.

The selected full pipeline (preprocessed cascade/ECC, normalized difference .12,
original cleanup) was rerun on house pair 000_1_00_0 and again rejected alignment.
Its correct application status is unable-to-compare; no box filter can repair
an empty detection caused by failed registration. The separate boxing diagnostic
uses the previously shown native-alignment normalized .12 mask (not the newer
SSIM/vegetation prototype). Its mask exactly matches the saved previous original
mask. Pixel F1 remains .4459785073, SHA256 on bool array bytes:
1b5a91d25434d40abd972710edfa0f6a826695ed0d0bf61eb1e13c92e20b3a6a.

Tested 125 combinations: component area max(64 pixels, {0,.05,.1,.25,.5}% of
valid image area); merge gap {disabled,0,4,8,16}px; minimum member-pixel density
{0,.25,.5,.65,.8}. Filtering only changes localization/alert decisions. Density
counts retained member-component pixels divided by valid pixels in each group's
rectangle. Filtering occurs before grouping; groups use original-box proximity.

Negative result: 25 original components, dominated by one 136120-pixel component.
Maximum predicted-versus-GT-region-box IoU remains .331864. No tested setting
achieves a one-to-one IoU>=.5 match. Raising minimum area to .25% (570px) or
reducing merge gap to4px leaves the same oversized box; density>=.65 with merging
removes all boxes and misses the actual change. Disabling merging plus .65
density keeps9 small background boxes but no useful foreground box. Original
and area/gap-only settings still correctly flag this changed LOCATION, although
localization is poor; this one changed pair cannot establish location alert
precision or performance on unchanged locations. GT connected-region boxes are
localization proxies, not semantic object instance annotations.

All parameter decisions use only the fixed mask/validity, not ground truth.
Ground truth is used for evaluation and the green reference box in figures.
Results are exploratory on a previously inspected test pair; not new independent
benchmark evidence. This demonstrates limits of these boxing heuristics on this
specific failure, not that boxing filters can never help other images.
Code added under Shaun's work with AI assistance; no commit or push performed.


### Removed discarded boxing experiment (December 15, 2026)

At Shaun's request, removed the experimental area/density filtering module,
standalone grid runner, and its five tests: `changedet/change/localization.py`,
`tools/boxing_experiment.py`, and `tests/test_localization.py`. Removed the README
instructions for that experiment and its packaged source copies. The earlier
experiment entry above remains a historical record of the negative result,
not a description of currently available functionality. Earlier box merging,
irregular outlines, the detector pipeline, and report remain in place. Numerical
results and comparison figures are retained without the discarded source code.
