""" defaults and units for the model configuration """
import os
from ..data import Dataset


OPACITY_DIR = "ktable/output/r50_g12/"              # k-distribution tables of the dayside runs (in HELIOS_DIR)
SAMPLING_OPACITY_DIR = "ktable/output/r10000_new/"  # opacity-sampling tables: transmission, post-processed emission
PARAM_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "param_retrieval.dat")
# vertical grid and solver of the dayside runs (README, "Findings behind the defaults")
LAYERS_PER_DECADE = 6.0         # layers per decade of pressure
MIN_LAYERS = 40                 # at least this many layers
TOA_RATIO = 1e-2                # the top lies at most at this fraction of the surface pressure
TOA_PRESSURE_BAR = 1e-7         # ... and at most at this pressure [bar]
CRITERION = 1e-4                # radiative equilibrium criterion (HELIOS's own default: 1e-8)
MAX_ITERATIONS = 1000           # iteration limit of a dayside run
POST_OPTIONS = dict(isothermal_layers="no")     # post-processing passes: as the iterative run
POST_RANGE_MARGIN = 1e-3        # relative margin of the post-processed range around the eclipse bands
MAX_SPECTRA_ENGINES = 2         # most recent eclipse/transit configurations per planet
N_RINGS = 64                    # Gauss-Legendre rings of the bare-rock disk
SPECTRUM_GRIDS = ("finest", "opacity")  # wavelengths of a bare rock's spectrum
CHI = 0.2                       # Koll's (2022) heat-engine efficiency
F_DAYSIDE = 2.0 / 3.0           # redistribution factor of a dayside without heat transport
SPECTRUM_RANGE_UM = (5.0, 20.0)  # calculate_spectra: range of the eclipse spectrum's band and post-processing pass
R_SUN_CM, R_JUP_CM, AU_CM = 6.957e10, 7.1492e9, 1.495978707e13
# the reference model of Retrieval.tune and Posterior.validate: HELIOS's standard settings (automatic layers, 10.5 per
# decade; top at 1e-9 bar; radiative criterion 1e-8; cold starts) and the eclipse from an opacity-sampling pass over
# its bands
REFERENCE = dict(toa_pressure_bar=1e-9, criterion=1e-8, layers_per_decade=None, min_layers=0, toa_ratio=1.0,
                 emission="post", warm_start=False)
# reference runs that stop above the criterion count up to this final residual, a retrieval's own default
# (retrieval.NONCONVERGED). With overlap "interpolation" about 1 in 100 stops above the criterion, at up to 1e-5, where
# the mixed opacities jump with temperature, and would otherwise count as L_ref = 0; with "average" none of 300 did
REFERENCE_NONCONVERGED = 1e-3
# HELIOS's k coefficients mixing method by overlap
OVERLAP_METHODS = {"average": "RO-average", "interpolation": "RO-interpolation"}
G_CGS, M_EARTH_G = 6.67430e-8, 5.9722e27            # cm^3 g^-1 s^-2, g


def convert_bar_to_helios(pressure_bar):
    """ returns a pressure [bar] in HELIOS's 10^-6 bar, as the decimal number it is (1e-7 bar: 0.1, not
    0.09999999999999999) """
    return float("{:.12g}".format(pressure_bar * 1e6))


def make_band_dataset(kind, bands):
    """ returns the Dataset a spectrum is computed for: bands itself if a Dataset, one band over a (lower, upper)
    range [um], None for None """
    if bands is None or isinstance(bands, Dataset):
        return bands
    lower, upper = bands
    return Dataset.from_bins(kind, [lower], [upper], [0.0], [1.0], name="{}-{} um".format(lower, upper))
