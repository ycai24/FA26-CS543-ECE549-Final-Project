"""Fixed method names shared by the pair viewer and benchmark runners."""

from . import orb, sift

BASELINES = {"sift": sift.register, "orb": orb.register}
METHODS = {**BASELINES, "orb_tuned": orb.register_tuned}
