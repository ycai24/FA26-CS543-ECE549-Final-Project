"""Preprocessing ablation: gamma + CLAHE before the cascade/ECC estimator."""

from ..preprocessing import clahe_gamma
from . import ecc


def register(ref, tgt):
    prepared_ref, prepared_tgt = clahe_gamma(ref, tgt)
    H, info = ecc.register(prepared_ref, prepared_tgt)
    return H, {**info, "method": "preprocessed_cascade_ecc"}
