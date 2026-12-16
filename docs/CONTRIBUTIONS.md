# Contribution and provenance log

Living record for the final project's individual-contribution statement. Updated during the Codex session dated December 15, 2026 (America/Chicago).

## Attribution rule

The original proposal assigned responsibilities to individuals, but assigned responsibilities do not establish authorship of code. Work added in this session is recorded under Shaun Huang's project work **with AI coding assistance (Codex)**. Do not retrospectively attribute these additions to another teammate merely because that person was originally assigned the topic. Confirm each member's actual work with them before finalizing the report, and follow the course's AI-assistance disclosure requirements.

## Pre-existing team work reused

Repository: `https://github.com/ycai24/FA26-CS543-ECE549-Final-Project`.
Base commit: `78108da25fd513713a279c7a3ea10b4135c5d8e2`.

The shared repository already contained:

- Synthetic benchmark generation, object additions/removals, no-change controls, known homographies, change masks, and degradation sweeps.
- Geometry helpers, synthetic and HPatches loaders, pixel metrics, evaluation infrastructure and plotting tools.
- SIFT/RANSAC, ORB/RANSAC and a tuned ORB variant.
- Registration tuning, validation, synthetic/HPatches experiment and reporting scripts.
- An absolute grayscale-difference reference detector and tests.

These components were audited and reused, not newly authored in this session. Preserve their existing Git authorship. The repository history includes a merged image-alignment contribution from Yuting's branch, but full individual credit should be confirmed with the team.

## Shaun's session work, with Codex assistance

### Completed before the full-project integration

- Compared the proposal and progress report against repository contents; identified missing cascade/ECC, change detectors, cleanup, real-data integration and unsupported illumination-normalization claims.
- Cloned the repository locally and created branch `shaun/registration-cascade-ecc`.
- Implemented tuned-ORB-first registration with SIFT fallback based on feature support and fitted residual checks.
- Implemented guarded ECC refinement with correct homography direction, target-coordinate overlap masking, coverage and update bounds, and a common-pixel correlation acceptance test.
- Added a separate registration comparison runner, keeping the original three-method experiment protocol intact.
- Fixed an existing evaluator crash when an entire group has failed registrations.
- Added regression and geometric tests. At this checkpoint, all 80 tests passed.
- Ran a 32-variant integration comparison from two underlying synthetic scenes. Cascade plus ECC reduced median corner error from approximately 0.411 to 0.078 px relative to cascade alone, without increasing success@5px. This was a smoke test, not final scientific validation.

### Implemented during full-project integration; implemented and covered by tests; experiments in progress

- Added robust global gain/offset-normalized intensity differences, SSIM dissimilarity, and gradient-orientation change maps.
- Added optional morphological cleanup and connected-component area filtering.
- Added gamma matching and CLAHE preprocessing with a separate registration ablation.
- Added explicit real-pair manifest loading and VL-CMU color-mask decoding, preserving ignored pixels and avoiding invented homography ground truth.
- Added one-to-one connected-region metrics and visible-grid ground-truth projection error.
- Extended the evaluator to expose detectors, cleanup, object-region metrics, false-positive rate and projection error.
- Addressed the constant-score threshold edge case so an unchanged zero map does not label every pixel changed.
- Added tests for detectors, normalization, valid regions, cleanup, real-data labels and region metrics.

### Data and evaluation status

- Downloaded the HPatches full-image archive from the dataset maintainers' published mirror. Extraction and evaluation are pending at this log checkpoint.
- The VL-CMU-CD download URL linked by two research repositories returned HTTP 404. No real change-detection results have been produced or claimed.
- Independent final synthetic experiments, full HPatches comparisons, report figures/tables and a final report draft are still pending at this checkpoint.

## Existing-file edits to disclose

See `docs/IMPLEMENTATION_NOTES.md` and `git diff` for the exact changes. At this checkpoint, edits include README instructions, metric edge-case fixes, method selection for the viewer, evaluator integration, the dataset dispatch interface and regression tests. Original SIFT/ORB implementations, feature matching, synthetic rendering, degradation and geometry code have not been rewritten.

## Provisional contribution sentence

> Shaun Huang integrated and evaluated the classical change-detection pipeline, implemented an ORB-to-SIFT fallback with guarded ECC refinement, added change-detection and preprocessing methods, and strengthened evaluation and failure-case tests, using AI coding assistance. The implementation reused the team's existing benchmark, baseline registration methods and evaluation framework.

This sentence is provisional: retain only completed and verified activities in the final report. In particular, do not claim that final evaluation is complete until the measured artifacts exist.

## Integration checkpoint

All 103 tests passed after adding the complete pair pipeline, reusable registration timing/cache, fixed-threshold and region metrics, and a source-disjoint experiment runner. The synthetic experiment uses six development and six held-out source photos, eight development scenes and sixteen held-out scenes, with thirty variants per scene. Thresholds are chosen only on development data. Full HPatches evaluation and real-data download are running.

## Final technical checkpoint

The technical implementation and measured studies are complete. Individual contribution wording remains deferred at the user's request; the facts below are retained for later use.

- Expanded and verified the synthetic source pool to 50 CC0 Poly Haven assets, 25 indoor and 25 outdoor, with 25 development and 25 held-out sources. Recorded asset authors, URLs and hashes, and rendered fixed perspective views from the original HDR assets.
- Generated 360 development variants from 12 scene templates and 720 held-out variants from 24 templates. Chose the detector and thresholds only on development data and ran oracle, cleanup, six-way registration and controlled-misalignment studies on held-out variants.
- Completed the full five-method HPatches study on 580 pairs. SIFT success@5px was 69.66%, fallback 62.59%, and fallback plus ECC 64.48%. ECC reduced the fallback median error from 2.736 to 1.823 px. The additions do not uniformly outperform SIFT.
- Downloaded, checked and prepared the binary VL-CMU-CD mirror: 3,732 augmented training pairs and 429 test pairs. The older Drive link failed, but the pinned Hugging Face mirror was usable. All 429 test pairs were evaluated with transferred synthetic-development settings. Documented the binary-label and black-padding support policies and avoided inventing geometric ground truth.
- Ran native alignment and six registration paths with/without cleanup on the real test split. The highest observed cleaned-mask F1 was approximately 0.190, with substantial registration failures; the report explicitly presents this as limited real-world transfer, not robust semantic change detection.
- Held-out synthetic oracle F1 increased from 0.219 for absolute differences to 0.434 for normalized differences, and to 0.456 with cleanup. The preprocessing-plus-ECC pipeline obtained end-to-end cleaned-mask F1 0.428, versus 0.335 for tuned ORB with cleanup.
- Added reproducible data-preparation, experiment, pair-inference and reporting commands, direct dependency versions, raw numerical outputs, scientific figures, Overleaf source and a compiled report draft.
- Fixed a float32 gradient-roundoff artifact using an identical-image regression test; re-evaluated both affected gradient runs after the fix. All 108 tests passed in the final test run.
- Existing teammate files edited: `.gitignore`, `README.md`, `changedet/datasets.py`, `changedet/change/__init__.py` (documentation), `changedet/evaluate.py`, `changedet/metrics.py`, `changedet/registration/_methods.py`, `changedet/registration/visualize.py`, and `tests/test_metrics.py`. Original SIFT/ORB algorithms, feature matching, geometry, synthetic generation, degradation and original registration-study scripts were preserved.
- All changes remain local. No commit, push, pull request or other remote publication has been made in this session.

This session work was completed under Shaun Huang's direction with Codex coding assistance. The original benchmark and baseline contributions remain credited to their existing Git authors. Final individual-contribution statements should be confirmed by the team rather than inferred from the original assignment of responsibilities.

The final report draft compiles to 11 pages. Its tables and figures are generated from saved measurements, the PDF pages were rendered and visually checked, and the pair-level command was exercised successfully on a fixed synthetic example. The exact file-change log is in `docs/IMPLEMENTATION_NOTES.md`; the original SIFT/ORB, feature-matching, geometry, rendering and degradation files were checked unchanged against the base commit.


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
