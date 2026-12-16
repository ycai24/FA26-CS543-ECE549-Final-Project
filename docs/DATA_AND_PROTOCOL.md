# Data and evaluation protocol

## Sources

- HPatches full sequences: the maintainers link to `https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip` from `https://github.com/hpatches/hpatches-dataset`. All 116 sequences and 580 pairs are evaluated at native image sizes. Cite Balntas et al., CVPR 2017, and the original sequence sources listed by HPatches.
- Synthetic source photos: 50 original CC0 Poly Haven HDR assets, 25 indoor and 25 outdoor. `experiments/polyhaven50_sources.json` records asset IDs, authors, source URLs, source MD5 and rendered SHA-256. These are locally rendered 90-degree perspective views of original HDR data, not website preview renders. One first-token asset family is selected per source to separate numbered captures. Source pools contain 25 development and 25 held-out assets with no shared selected family or source file. License: `https://polyhaven.com/license`.
- VL-CMU-CD: binary-255 mirror `Flourish/VL-CMU-CD`, Hugging Face revision `fafe253ee82723e352d146379f7613da4fd7133b`. The older Drive URL linked by other research projects returned 404 in this session. The downloaded mirror contains 3,732 training pairs (including rotated augmentations) and 429 test pairs. Only the 429 test pairs are evaluated. Source: `https://huggingface.co/datasets/Flourish/VL-CMU-CD`.

## Label and support conventions

Synthetic homographies map target pixels to reference pixels. Change masks and valid regions are on the reference grid. Occlusion is excluded by default by the inherited generator; illumination and shadows are not labeled as object changes.

The binary real-data mirror uses white/255 for change and black/0 for background. Its image pairs are already approximately registered. Black padding connected to the image boundary is excluded through a documented image-only support heuristic; interior black pixels remain valid. This is not an official acquisition mask. The real-data manifest records explicit reference, target, mask, split, encoding and validity-mask paths. No label is resized or inferred from image differences.

For original VL-CMU color labels, the separate palette decoder interprets black as ignored, white as unchanged and documented colored classes as changed. Do not apply a grayscale threshold to those color labels. Palette and binary encodings must be named explicitly.

## Development and test protocol

The final synthetic collection has 12 development scenes and 24 held-out scenes, each rendered in 30 conditions: 360 development pairs and 720 test pairs. Development/test use different source pools and seeds (543/1543). They include object additions, removals and unchanged controls. Severity variants share underlying scene draws and are correlated; the pair count is not an independent-photo count.

Thresholds are chosen using pooled pixel F1 on oracle-aligned development pairs. Frozen thresholds are 0.12 (absolute), 0.12 (normalized), 0.30 (SSIM), and 0.50 (gradient). The normalized detector is chosen on development data for all registration ablations and real-data transfer. Cleanup settings are fixed rather than selected on the test masks. No real test labels are used to tune the detector or threshold. The full HPatches evaluation is a separate registration test.

We compare oracle detector outputs with/without cleanup, six synthetic registration paths with the same selected detector, controlled 0/1/2/4/8 px misalignment, five registration methods on full HPatches, and native alignment plus six registration paths on all real test pairs.

## Metrics and interpretation

- Ground-truth alignment: target-corner error, success at 1/3/5/10 px, failures, and a visible 21x17 grid projection error where available. Failure models stay in the denominator.
- Change detection: pixel precision, recall, F1, IoU, false-positive rate, raw-score PR curves/AP, and runtime. Uncovered ground-truth-valid pixels count as not detected. Best F1 over a PR curve is optimistic and is distinguished from the fixed development threshold.
- Cleanup is evaluated only in fixed-mask metrics; raw-score AP is unchanged by cleanup and is labeled accordingly.
- Connected-region metrics use one-to-one IoU matching at 0.5. They are a binary-component proxy, not semantic instance annotations.
- Runtime is single-pass wall-clock with one OpenCV thread per process. Other tasks may affect machine load; no timing confidence interval is claimed. Registration cache reuses the measured estimator time across cleanup ablations instead of timing a cache lookup as registration.
- The mirror's provenance and our padding policy limit comparability with published VL-CMU-CD scores. Real scenes lack homography ground truth, so geometric accuracy is not claimed from detection scores.

## Earlier pilot

`data/synth/smoke`, `results/registration_smoke`, and the scikit-image-source `data/final` / `results/final_synthetic` are pilot/integration artifacts. They are not the final 50-asset experiment. `results/final_polyhaven`, `results/hpatches_complete` and `results/final_real` are the final measured outputs used by the report.
