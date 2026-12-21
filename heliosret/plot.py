""" plots of Posteriors (heliosret.posterior): the corner plot of the sampled and derived quantities with the prior, the
posterior model against the data, and the T-P profiles of posterior draws. Each takes one Posterior or several to
overlay, saves the figure to path if given, and returns it. """
import re
import numpy as np

from .parameters import NUISANCE, make_label, list_composition_parameters
from .reweighting import calculate_weighted_quantiles

# Preserve saved scripts that import plot functions, helpers or style constants here.
from .plotting.common import (
    BAND_ALPHA, DATA_COLOR, FRAME_WIDTH, GRID_COLOR, NOTE_COLOR, PERCENTILES, PRIOR_COLOR, RUN_COLORS,
    calculate_quantiles, make_list, save_figure, style_axes,
)
from .plotting.corner import (
    CORNER_SPACING, FILL_ALPHA, FONT, LABEL_GAP_IN, LEVELS, MARGIN_IN, MAX_DECIMALS, N_BINS, N_PRIOR_DRAWS,
    N_TICKS, PANEL_IN, RANGE_QUANTILES, SMOOTH, TICK_MARGIN, count_decimals, find_corner_quantities,
    format_number, make_inner_locator, place_axis_labels, plot_corner,
)
from .plotting.spectra import (
    BANDPASS_HEIGHT, LABEL_BOX, LABEL_FONT, LABEL_MARGIN, LABEL_ROOM, LABEL_WIDTH, MODEL_COLORS,
    MODEL_MARKER_COLORS, MODEL_OFFSET, PHOTOMETRY_PAD, SPECTRA_PANEL_IN, SPECTRUM_PAD, find_band_centers,
    find_half_maximum, find_model_segments, find_panel_range, is_same_dataset, label_percentiles,
    plot_bandpass, plot_data, plot_model_band, plot_spectra,
)
from .plotting.profiles import DRAW_ALPHA, plot_profile, plot_profiles
