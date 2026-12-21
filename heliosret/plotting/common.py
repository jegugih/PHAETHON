"""Figure styles, weighted summaries and output shared by the posterior plots."""
import numpy as np

from ..inference.reweighting import calculate_weighted_quantiles

# Paul Tol's colors (colorblind-safe, also against the gold of the eclipse data): one per overlaid run
RUN_COLORS = ("#004488", "#BB5566", "#117733", "#66CCEE")
DATA_COLOR = "#E4AC00"                  # eclipse data
BAND_ALPHA = 0.3
PRIOR_COLOR = "0.88"
NOTE_COLOR = "0.25"
GRID_COLOR = "0.9"
FRAME_WIDTH = 1.3
PERCENTILES = (0.025, 0.16, 0.5, 0.84, 0.975)


def calculate_quantiles(values, weights, levels):
    """ returns the weighted quantiles of the finite values """
    finite = np.isfinite(values) & (weights > 0)
    return calculate_weighted_quantiles(values[finite], weights[finite] / weights[finite].sum(), levels)


def make_list(posteriors):
    """ returns one Posterior or several as a list """
    return list(posteriors) if isinstance(posteriors, (list, tuple)) else [posteriors]


def style_axes(ax):
    """ sets the frame and tick widths """
    ax.tick_params(width=FRAME_WIDTH)
    for spine in ax.spines.values():
        spine.set_linewidth(FRAME_WIDTH)


def save_figure(fig, path):
    """ saves the figure to path, if given """
    if path is not None:
        fig.savefig(path, dpi=150)
