"""SSIM dissimilarity on a fixed [0, 1] scale; no per-image score rescaling."""

import numpy as np
from skimage.metrics import structural_similarity

from ._common import finish, prepare


def change_map(ref, aligned, valid):
    a, b = prepare(ref, aligned, valid)
    size = min(7, *a.shape)
    if size % 2 == 0:
        size -= 1
    if size < 3:
        return finish(np.abs(a - b), valid)
    _, similarity = structural_similarity(a, b, data_range=1.0, win_size=size, full=True)
    return finish((1.0 - similarity) / 2.0, valid, radius=size // 2)
