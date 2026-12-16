"""Generate final tables, scientific figures, and an Overleaf report from saved runs."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .change._methods import METHODS as DETECTORS
from .change.postprocess import cleanup
from .datasets import SynthDataset
from .experiments import summarize
from .geometry import warp_to_ref

LABELS = {"sift": "SIFT", "orb": "ORB", "orb_tuned": "Tuned ORB", "cascade": "Fallback",
          "cascade_ecc": "Fallback + ECC", "preprocessed_cascade_ecc": "Preprocess + ECC",
          "identity": "Native alignment", "absdiff": "Absolute", "normalized": "Normalized",
          "ssim": "SSIM", "gradient": "Gradient"}
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11})

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#777777"]


def read_rows(path):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ["tp", "fp", "fn", "tn", "object_tp", "object_fp", "object_fn"]:
            if key in row:
                row[key] = int(row[key])
        for key in ["cd_time_s", "reg_time_s", "corner_err"]:
            if key in row:
                row[key] = float(row[key])
        row["reg_failed"] = row.get("reg_failed") == "True"
    return rows


def fmt(value, places=3):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return "--"
    if not np.isfinite(number):
        return "--" if np.isnan(number) else r"$\infty$"
    return f"{number:.{places}f}"


def table(path, header, rows):
    content = [r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule",
               " & ".join(header) + r" \\", r"\midrule"]
    content += [" & ".join(row) + r" \\" for row in rows]
    content += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(content) + "\n")


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def oracle_plots(root, out):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    names = list(DETECTORS)
    for i, clean in enumerate([False, True]):
        stats = []
        for name in names:
            label = f"oracle_{name}_{'clean' if clean else 'raw'}"
            result = summarize(label, read_rows(root / label / "per_pair.csv"))
            stats.append(result)
            rows.append([LABELS[name] + (" + cleanup" if clean else ""), fmt(result['precision']),
                         fmt(result['recall']), fmt(result['f1']), fmt(result['iou']), fmt(result['region_f1']), fmt(result['mean_detection_ms'],1)])
        for ax, metric in zip(axes, ["f1", "iou"]):
            ax.bar(np.arange(4) + (i - .5) * .35, [s[metric] for s in stats], width=.35,
                   label="Cleanup" if clean else "Raw mask", color=COLORS[i])
            ax.set_xticks(np.arange(4), [LABELS[n] for n in names])
            ax.set_ylim(0, 1)
            ax.set_ylabel(metric.upper())
            ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend()
    fig.suptitle("Held-out synthetic detection with ground-truth alignment")
    fig.tight_layout()
    save(fig, out / "figures/oracle_detection.png")
    table(out / "tables/oracle.tex", ["Detector", "Precision", "Recall", "F1", "IoU", "Region F1", "Time ms"], rows)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, factor in zip(axes.flat, ["viewpoint", "noise", "blur", "illum", "shadow", "occlusion"]):
        for i, name in enumerate(names):
            groups = json.loads((root / f"oracle_{name}_raw/summary.json").read_text())["groups"]
            points = sorted((float(k.split('_')[1]), v['change']['f1']) for k, v in groups.items()
                            if k.startswith(factor + '_'))
            ax.plot([p[0] for p in points], [p[1] for p in points], '-o', color=COLORS[i], label=LABELS[name], markersize=3)
        ax.set_title(factor)
        ax.set_ylim(0, 1)
        ax.set_ylabel("F1")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Fixed development-selected thresholds; oracle alignment")
    fig.tight_layout()
    save(fig, out / "figures/degradation_sweeps.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    for i, name in enumerate(names):
        curves = json.loads((root / f"oracle_{name}_raw/pr_curves.json").read_text())
        curve = curves.get('mixed')
        if curve:
            ax.plot(curve['recall'], curve['precision'], color=COLORS[i], label=LABELS[name])
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision", title="Mixed degradations: raw score maps")
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, out / "figures/precision_recall.png")


def alignment_plots(root, out):
    names = ["sift", "orb", "orb_tuned", "cascade", "cascade_ecc", "preprocessed_cascade_ecc"]
    table_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, clean in enumerate([False, True]):
        stats = [summarize(n, read_rows(root / f"endtoend_{n}_{'clean' if clean else 'raw'}/per_pair.csv")) for n in names]
        axes[1].bar(np.arange(len(names)) + (i - .5) * .35, [r['f1'] for r in stats], width=.35,
                    color=COLORS[i], label="Cleanup" if clean else "Raw mask")
        if not clean:
            axes[0].bar(np.arange(len(names)), [100 * r['success_5px'] for r in stats], color=COLORS[:6])
            for n, r in zip(names, stats):
                table_rows.append([LABELS[n], fmt(100*r['success_5px'], 1), fmt(r['median_corner_px']),
                                   fmt(r['mean_registration_ms'], 1), fmt(r['mean_pipeline_ms'],1), fmt(r['f1']), fmt(r['iou'])])
    for ax in axes:
        ax.set_xticks(np.arange(len(names)), [LABELS[n] for n in names], rotation=25, ha='right', fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel("Registration success at 5 px (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("End-to-end F1")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.tight_layout()
    save(fig, out / "figures/alignment_endtoend.png")
    table(out / "tables/endtoend.tex", ["Registration", "Success (\\%)", "Median px", "Reg. ms", "Pipeline ms", "F1", "IoU"], table_rows)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, clean in enumerate([False, True]):
        groups = json.loads((root / f"misalignment_{'clean' if clean else 'raw'}/summary.json").read_text())['groups']
        points = sorted((v['perturb_px'], v['change']['f1']) for v in groups.values())
        ax.plot([p[0] for p in points], [p[1] for p in points], '-o', label="Cleanup" if clean else "Raw mask", color=COLORS[i])
    ax.set(xlabel="Injected mean corner error (px)", ylabel="Detection F1", ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, out / "figures/misalignment.png")


def hpatches_table(root, out):
    rows = []
    for name in ["sift", "orb", "orb_tuned", "cascade", "cascade_ecc"]:
        data = read_rows(root / name / 'per_pair.csv')
        for subset in ['all', 'i', 'v']:
            selected = data if subset == 'all' else [r for r in data if r['set'] == 'hpatches_' + subset]
            result = summarize(name, selected)
            rows.append([LABELS[name] + ' (' + subset + ')', str(len(selected)),
                         fmt(100*result['success_5px'], 1), fmt(result['median_corner_px']),
                         str(result['registration_failures']), fmt(result['mean_registration_ms'], 1)])
    table(out / 'tables/hpatches.tex', ['Method (subset)', 'Pairs', 'Success (\\%)', 'Median px', 'Failures', 'Time ms'], rows)


def real_table(root, out):
    rows = []
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = ['identity', 'sift', 'orb', 'orb_tuned', 'cascade', 'cascade_ecc', 'preprocessed_cascade_ecc']
    for i, clean in enumerate([False, True]):
        stats = [summarize(n, read_rows(root / f"{n}_{'clean' if clean else 'raw'}/per_pair.csv")) for n in names]
        ax.bar(np.arange(len(names)) + (i-.5)*.35, [r['f1'] for r in stats], width=.35,
               color=COLORS[i], label='Cleanup' if clean else 'Raw mask')
        for name, result in zip(names, stats):
            rows.append([LABELS[name] + (' + cleanup' if clean else ''), fmt(result['precision']),
                         fmt(result['recall']), fmt(result['f1']), fmt(result['iou']), str(result['registration_failures']), fmt(result['mean_pipeline_ms'],1)])
    ax.set_xticks(np.arange(len(names)), [LABELS[n] for n in names], rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('Pixel F1')
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    save(fig, out / 'figures/real_detection.png')
    table(out / 'tables/real.tex', ['Registration', 'Precision', 'Recall', 'F1', 'IoU', 'Failures', 'Time ms'], rows)


def qualitative(data, settings, out):
    samples = SynthDataset(data / 'test', sets=['mixed'], limit=2)
    name = settings['best_detector']
    threshold = settings[name]['threshold']
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 10.5))
    titles = ['Reference', 'Target', 'Oracle-aligned target', 'Ground truth', 'Raw prediction', 'Cleaned prediction']
    for row, sample in enumerate(samples):
        aligned, foot = warp_to_ref(sample.tgt, sample.H_gt, sample.ref.shape)
        region = sample.valid & foot
        score = DETECTORS[name](sample.ref, aligned, region)
        prediction = (score >= threshold) & region
        cleaned = cleanup(prediction, region)
        for i, image in enumerate([sample.ref, sample.tgt, aligned, sample.mask_gt & sample.valid, prediction, cleaned]):
            axes[row * 2 + i // 3, i % 3].imshow(image, cmap='gray' if image.ndim == 2 else None, vmin=0 if image.ndim == 2 else None,
                                vmax=1 if image.ndim == 2 else None)
            axes[row * 2 + i // 3, i % 3].axis('off')
            axes[row * 2 + i // 3, i % 3].set_title(titles[i], fontsize=12)
    fig.tight_layout()
    save(fig, out / 'figures/qualitative_synthetic.png')



def qualitative_real(data, settings, out):
    from itertools import islice
    from .datasets import open_dataset
    from .registration.ecc import register
    ds = open_dataset('pairs', data, ['test'])
    samples = [sample for i, sample in enumerate(islice(ds, 101)) if i in (0, 100)]
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 10.5))
    detector = DETECTORS[settings['best_detector']]
    threshold = settings[settings['best_detector']]['threshold']
    titles = ['Reference', 'Target', 'Ground truth', 'Native + cleanup', 'ECC-aligned target', 'ECC + cleanup']
    for row, sample in enumerate(samples):
        native = detector(sample.ref, sample.tgt, sample.valid)
        native_mask = cleanup((native >= threshold) & sample.valid, sample.valid)
        cv2.setRNGSeed(0)
        H, _ = register(sample.ref, sample.tgt)
        aligned = np.full_like(sample.ref, 180)
        result = np.zeros_like(sample.mask_gt)
        if H is not None:
            aligned, foot = warp_to_ref(sample.tgt, H, sample.ref.shape)
            valid = sample.valid & foot
            score = detector(sample.ref, aligned, valid)
            result = cleanup((score >= threshold) & valid, valid)
        for i, image in enumerate([sample.ref, sample.tgt, sample.mask_gt & sample.valid, native_mask, aligned, result]):
            axes[row * 2 + i // 3, i % 3].imshow(image, cmap='gray' if image.ndim == 2 else None)
            axes[row * 2 + i // 3, i % 3].axis('off')
            axes[row * 2 + i // 3, i % 3].set_title(titles[i], fontsize=12)
    fig.tight_layout()
    save(fig, out / 'figures/qualitative_real.png')


def write_numbers(synthetic, hpatches, real, out):
    macros = {}
    for name, prefix in [('sift','HPSift'),('cascade','HPCascade'),('cascade_ecc','HPEcc')]:
        r=summarize(name,read_rows(hpatches/name/'per_pair.csv'))
        macros[prefix+'Success']=fmt(100*r['success_5px'],2)
        macros[prefix+'Median']=fmt(r['median_corner_px'])
    for name, macro in [('oracle_normalized_raw','SyntheticOracleFOne'),('oracle_normalized_clean','SyntheticCleanFOne')]:
        r=summarize(name,read_rows(synthetic/name/'per_pair.csv'))
        macros[macro]=fmt(r['f1'])
    for name, macro in [('identity_clean','RealNativeFOne'),('cascade_ecc_clean','RealEccFOne')]:
        r=summarize(name,read_rows(real/name/'per_pair.csv'))
        macros[macro]=fmt(r['f1'])
    (out/'numbers.tex').write_text(''.join('\\newcommand{\\'+key+'}{'+value+'}\n' for key,value in macros.items()))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--synthetic', type=Path, default=Path('results/final_polyhaven'))
    p.add_argument('--hpatches', type=Path, default=Path('results/hpatches_complete'))
    p.add_argument('--real', type=Path, default=Path('results/final_real'))
    p.add_argument('--data', type=Path, default=Path('data/final_polyhaven'))
    p.add_argument('--real-data', type=Path, default=Path('data/VL-CMU-CD-binary255'))
    p.add_argument('--out', type=Path, default=Path('report'))
    args = p.parse_args()
    for folder in ['figures', 'tables']:
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    settings = json.loads((args.synthetic / 'frozen_settings.json').read_text())
    oracle_plots(args.synthetic, args.out)
    alignment_plots(args.synthetic, args.out)
    hpatches_table(args.hpatches, args.out)
    real_table(args.real, args.out)
    qualitative(args.data, settings, args.out)
    qualitative_real(args.real_data, settings, args.out)
    write_numbers(args.synthetic,args.hpatches,args.real,args.out)
    print('Generated report tables and figures in', args.out)


if __name__ == '__main__':
    main()
