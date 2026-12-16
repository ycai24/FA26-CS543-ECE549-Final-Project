"""Named change maps used consistently by the evaluator and the pair demo."""

from . import gradient, normalized, reference, ssim

METHODS = {
    "absdiff": reference.absdiff,
    "normalized": normalized.change_map,
    "ssim": ssim.change_map,
    "gradient": gradient.change_map,
}
