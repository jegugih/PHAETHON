""" supports older callers that constructed the two-planet engine directly """
from .multiplanet import MultiplanetForward
from ..io.legacy import LEGACY_DEPTH, LegacyTransit
from ..parameters.planetary import DEFAULT_PREFIXES, split_parameters


def companion_values(values):
    """ returns the companion's unprefixed parameters for older callers """
    return split_parameters(values, DEFAULT_PREFIXES)[1]


class JointForward(MultiplanetForward):
    """ translates the old optional depth coordinate into a geometric companion """

    def __init__(self, primary, transit, companion=None):
        if companion is None:
            fixed = {}
            if LEGACY_DEPTH in primary.fixed:
                fixed["depth_ppm"] = primary.fixed[LEGACY_DEPTH]
            companion = LegacyTransit().make_forward(transit=transit.companion, fixed=fixed)
        super().__init__(primary, companion, DEFAULT_PREFIXES, primary.fixed, transit)
