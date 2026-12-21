""" reads the original transit-depth coordinate without changing its prior or saved samples """
import numpy as np

from ..engines.bare_rock import PPM_PER_FRACTION
from ..models.bare_rock import BareRock

LEGACY_DEPTH = "depth_c_ppm"   # original companion coordinate [ppm]


class LegacyTransit(BareRock):
    """ interprets a saved depth in ppm as a bare-rock radius ratio at evaluation time """

    def list_parameters(self, composition=None, fill=None):
        return ["depth_ppm"]

    def find_missing_parameters(self, given, composition=None, fill=None):
        return [] if "depth_ppm" in given else ["depth_ppm"]

    def make_forward(self, **options):
        """ adapts a legacy depth prior to the geometric transit engine """
        return LegacyDepthForward(super().make_forward(**options))


class LegacyDepthForward:
    """ keeps both fixed and sampled depths in the checkpoint's original coordinates """

    def __init__(self, forward):
        self.forward = forward
        self.eclipse, self.transit = forward.eclipse, forward.transit

    def __call__(self, theta, keep=False):
        depth_ppm = theta.get("depth_ppm", self.forward.fixed.get("depth_ppm"))
        if depth_ppm is None or depth_ppm < 0:
            return None
        radius = np.sqrt(depth_ppm / PPM_PER_FRACTION)
        return self.forward({"Rp_Rs": radius}, keep=keep)
