"""Absolute difference after robust global grayscale gain/offset matching."""

import numpy as np

from ._common import finish, prepare


def change_map(ref, aligned, valid):
    a, b = prepare(ref, aligned, valid)
    if not valid.any():
        return np.zeros(valid.shape, np.float32)
    qa = np.percentile(a[valid], [25, 50, 75])
    qb = np.percentile(b[valid], [25, 50, 75])
    # Quantiles reduce the influence of a minority of genuinely changed pixels.
    spread_a, spread_b = qa[2] - qa[0], qb[2] - qb[0]
    gain = np.clip(spread_a / spread_b, 0.5, 2.0) if spread_b > 0.01 else 1.0
    corrected = np.clip((b - qb[1]) * gain + qa[1], 0, 1)
    return finish(np.abs(a - corrected), valid)
