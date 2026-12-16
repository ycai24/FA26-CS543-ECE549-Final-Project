"""Reproduce an exploratory real-pair refinement; frozen benchmarks are unchanged."""
import argparse
import json
from itertools import islice
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from changedet.datasets import open_dataset
from changedet.change.normalized import change_map
from changedet.change.postprocess import cleanup
from changedet.change.seasonal import refine
from changedet.change.boxes import component_boxes, irregular_regions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sample-index', type=int, default=0)
    parser.add_argument('--suppress-vegetation', action='store_true')
    args = parser.parse_args()
    if args.sample_index < 0: parser.error('sample-index must be nonnegative')
    sample = next(islice(open_dataset('pairs', args.data, ['test']), args.sample_index, None))
    args.out.mkdir(parents=True, exist_ok=False)
    # Use the dataset's existing alignment; no failed-registration fallback is
    # silently introduced into the project evaluation pipeline.
    original = cleanup((change_map(sample.ref, sample.tgt, sample.valid) >= .12)
                       & sample.valid, sample.valid)
    settings = dict(threshold=.4, suppress_vegetation=args.suppress_vegetation,
                    vegetation_dilation=5, min_area=256, opening_size=5, closing_size=11)
    refined, score, vegetation = refine(sample.ref, sample.tgt, sample.valid, **settings)
    np.save(args.out/'refined_ssim_score.npy', score)
    def counts(mask):
        tp = int((mask & sample.mask_gt & sample.valid).sum())
        fp = int((mask & ~sample.mask_gt & sample.valid).sum())
        fn = int((~mask & sample.mask_gt & sample.valid).sum())
        return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp,1),
                    recall=tp/max(tp+fn,1), f1=2*tp/max(2*tp+fp+fn,1))
    def outlines(mask):
        result = sample.ref.copy()
        boxes = component_boxes(mask, sample.valid, 64)
        regions = irregular_regions(boxes, mask.shape, 8, 3)
        for region in regions:
            rings = [np.array(r, np.int32).reshape(-1,1,2) for r in region['rings']]
            cv2.drawContours(result, rings, -1, (255,155,0), 2)
        return result, len(regions)
    original_outline, old_groups = outlines(original)
    refined_outline, new_groups = outlines(refined)
    old, new = counts(original), counts(refined)
    error = np.zeros_like(sample.ref)
    error[refined & sample.mask_gt & sample.valid] = [35,195,90]
    error[refined & ~sample.mask_gt & sample.valid] = [240,60,160]
    error[~refined & sample.mask_gt & sample.valid] = [255,165,30]
    error[~sample.valid] = 100
    veg_view = sample.ref.copy()
    veg_view[vegetation] = (.4*veg_view[vegetation]+.6*np.array([50,255,80])).astype(np.uint8)
    images = [sample.ref,sample.tgt,sample.mask_gt & sample.valid,
              original,refined,error,original_outline,refined_outline,veg_view]
    titles = ['Reference','Target','Ground truth',
              f'Original prediction: F1 {old["f1"]:.3f}',f'Refined prediction: F1 {new["f1"]:.3f}',
              'Refined: correct / false / missed',
              f'Original outlines ({old_groups} groups)',f'Refined outlines ({new_groups} groups)',
              'Likely vegetation (green tint)']
    fig, axes = plt.subplots(3,3,figsize=(11,12))
    for ax,image,title in zip(axes.flat,images,titles):
        ax.imshow(image,cmap='gray',vmin=0,vmax=1 if image.ndim==2 else 255)
        ax.set_title(title,fontsize=11);ax.axis('off')
    fig.suptitle('Real example: reducing false detections',fontsize=16,y=.995)
    fig.text(.5,.012,'Error map: green = correct change; pink = false change; orange = missed change.\nExploratory settings inspected on this example; not a held-out benchmark improvement.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.05,1,.975],h_pad=2.8)
    fig.savefig(args.out/'comparison.png',dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    for name, image in [('reference',sample.ref),('target',sample.tgt),('original_outline',original_outline),('refined_outline',refined_outline),('refined_errors',error)]:
        cv2.imwrite(str(args.out/f'{name}.png'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    for name,mask in [('ground_truth',sample.mask_gt),('valid',sample.valid),('original_mask',original),('refined_mask',refined),('vegetation',vegetation)]:
        cv2.imwrite(str(args.out/f'{name}.png'),mask.astype(np.uint8)*255)
    report = dict(sample=sample.meta, original=old, refined=new, settings=settings,
                  original_groups=old_groups,refined_groups=new_groups,
                  alignment='dataset native alignment; no estimated warp used',
                  selection='settings explored on this test example; ground truth used for comparison metrics, not prediction input',
                  fp_reduction_fraction=1-new['fp']/max(old['fp'],1))
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
