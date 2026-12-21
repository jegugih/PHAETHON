""" the forward models as their user describes them: a planet with an atmosphere (HELIOS radiative-convective dayside
column with Koll's f, HELIOS-EOS transmission through the limbs) or a bare rock. A model holds the star, the planet and
a value for every parameter; a parameter stays fixed at its value unless a Retrieval gives it a prior. The HELIOS
engine (heliosret.forward) is built from the model once the data are known.
Units: R_star [R_Sun], temperatures [K], M_p [M_Earth], gravity [cm s^-2], pressures [bar], wavelengths [um], depths
[ppm]. Paths: absolute, or relative to the working directory or to HELIOS_DIR. """
from .. import HELIOS_DIR
from ..data import Dataset
from ..parameters.resolution import get_value, resolve_fixed
from ..stellar import (
    STAR_GRID_TOLERANCE, OPACITY_FILE_ENDINGS, resolve_path, convert_to_stored_path, read_opacity_wavelengths,
    list_star_datasets, find_star_dataset, find_finest_star_dataset,
)
from ..engines.resources import register_forward, close_forward, close_forwards
from ..parameters import (
    PROFILE_TYPES, COUPLED_LIMBS, AEROSOL_PARAMETERS, CONTAMINATION_PARAMETERS, ALTERNATIVES,
    list_composition_parameters, list_profile_parameters,
)
from .configuration import (
    OPACITY_DIR, SAMPLING_OPACITY_DIR, PARAM_FILE, LAYERS_PER_DECADE, MIN_LAYERS, TOA_RATIO, TOA_PRESSURE_BAR,
    CRITERION, MAX_ITERATIONS, POST_OPTIONS, POST_RANGE_MARGIN, MAX_SPECTRA_ENGINES, N_RINGS, SPECTRUM_GRIDS,
    CHI, F_DAYSIDE, SPECTRUM_RANGE_UM, R_SUN_CM, R_JUP_CM, AU_CM, REFERENCE, REFERENCE_NONCONVERGED,
    OVERLAP_METHODS, G_CGS, M_EARTH_G, convert_bar_to_helios, make_band_dataset,
)
from .planet import Planet
from .atmosphere import Atmosphere
from .bare_rock import BareRock


MODELS = {"Atmosphere": Atmosphere, "BareRock": BareRock}


def make_model(description):
    """ returns the model of a description (Planet.get_description); an Atmosphere saved before overlap existed
    (2026-12-16) gets "interpolation", the random overlap of its run """
    arguments = dict(description["arguments"])
    if description["model"] == "Atmosphere":
        arguments.setdefault("overlap", "interpolation")
        # Older hybrid posterior files replaced the free gases after equilibrium.
        chemistry = arguments.get("equilibrium")
        if chemistry and chemistry.get("free_gases") and "element_budget" not in chemistry:
            arguments["equilibrium"] = dict(chemistry, element_budget=False)
    return MODELS[description["model"]](**arguments)
