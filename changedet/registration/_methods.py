"""Fixed method names shared by the pair viewer and benchmark runners."""

from . import cascade, ecc, orb, sift

BASELINES = {"sift": sift.register, "orb": orb.register}
METHODS = {**BASELINES, "orb_tuned": orb.register_tuned}

# Existing benchmark scripts retain their original fixed three-method protocol.
IMPROVEMENTS = {"cascade": cascade.register, "cascade_ecc": ecc.register}
ALL_METHODS = {**METHODS, **IMPROVEMENTS}
