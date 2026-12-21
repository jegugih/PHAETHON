"""Corner panels, prior overlays and axis labels."""
import re

import numpy as np

from ..parameters.definitions import NUISANCE, list_composition_parameters, make_label
from .common import (
    BAND_ALPHA, PERCENTILES, PRIOR_COLOR, RUN_COLORS, calculate_quantiles, make_list, save_figure, style_axes,
)

# corner plot
N_BINS = 30
SMOOTH = 1.0                            # smoothing of the 2D histograms [bins]
LEVELS = (1 - np.exp(-0.5), 1 - np.exp(-2.0))   # probability inside the 1 and 2 sigma contours
FILL_ALPHA = (0.0, 0.2, 0.45)           # outside 2 sigma, between 1 and 2 sigma, inside 1 sigma
RANGE_QUANTILES = (0.005, 0.995)        # posterior tails left off the axes
N_PRIOR_DRAWS = 100000
PANEL_IN = 2.26                         # size of a corner panel [in]
MARGIN_IN = dict(left=1.75, right=0.35, bottom=1.75)
N_TICKS = 4                             # ticks per axis, at most
TICK_MARGIN = 0.1                       # no ticks in this outer fraction of an axis: their labels would run into the
                                        # next panel's
LABEL_GAP_IN = 0.1                      # between the tick labels and the axis labels [in]
CORNER_SPACING = 0.05                   # between corner panels [panel size]
FONT = dict(tick=15, label=18, title=18, value=16)
MAX_DECIMALS = 6


def find_corner_quantities(posterior, view="pressure", nuisance=False):
    """ returns the names of the quantities a corner plot shows by default: for an atmosphere the gases' log partial
    pressures (view "pressure") or log mixing ratios ("vmr"), log_p_surf and mu, then the other sampled parameters
    (those of the star, the orbit and the data only with nuisance), then T_surface; quantities that do not vary are
    left out """
    quantities, weights = posterior.calculate_quantities(), posterior.weights
    retrieval = posterior.retrieval
    names, composition = [], set()
    planets = [] if retrieval is None else retrieval.list_planets()
    nuisance_names = set(NUISANCE)
    for planet in planets:
        nuisance_names.update(planet.make_name(name) for name in NUISANCE)
        if not planet.has_uniform_composition:
            continue
        # Add the selected composition coordinates separately for each atmosphere.
        gases = planet.model.gases
        coordinate = "log_p_" if view == "pressure" else "log_x_"
        names.extend(planet.make_name(coordinate + gas) for gas in gases)
        names.extend(planet.make_name(name) for name in ("log_p_surf", "mu"))
        local = list_composition_parameters(gases, planet.composition_type, planet.fill)
        composition.update(planet.make_name(name) for name in local)
        composition.update(planet.make_name(prefix + gas) for prefix in ("log_p_", "log_x_") for gas in gases)
    for name in posterior.names:
        hidden = name in nuisance_names or name.startswith(("offset_", "jitter_"))
        if name not in composition and name not in names and (nuisance or not hidden):
            names.append(name)
    prefixes = retrieval.prefixes if retrieval and retrieval.planet_names else ("",)
    names.extend(prefix + "T_surface" for prefix in prefixes if prefix + "T_surface" in quantities)
    varying = []
    for name in names:
        if name in quantities:
            low, high = calculate_quantiles(quantities[name], weights, RANGE_QUANTILES)
            if high > low:
                varying.append(name)
    return varying


def make_inner_locator():
    """ returns a tick locator of at most N_TICKS ticks that leaves the outer TICK_MARGIN of the axis free """
    from matplotlib.ticker import MaxNLocator

    class InnerLocator(MaxNLocator):
        def tick_values(self, vmin, vmax):
            ticks = super().tick_values(vmin, vmax)
            margin = TICK_MARGIN * (vmax - vmin)
            return ticks[(ticks >= vmin + margin) & (ticks <= vmax - margin)]

    return InnerLocator(N_TICKS)


def place_axis_labels(fig, axes):
    """ moves the axis labels of a corner plot just beyond its longest tick labels, the same distance for all """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def measure_tick_labels(axis, side):
        # how far [in] the tick labels reach below (side 0: x axis) or left of (side 1: y axis) the panel
        edge = axis.axes.get_window_extent(renderer)
        boxes = [label.get_window_extent(renderer) for label in axis.get_ticklabels() if label.get_text()]
        reach = [(edge.y0 - box.y0) if side == 0 else (edge.x0 - box.x0) for box in boxes]
        return max(reach + [0.0]) / fig.dpi

    below = max(measure_tick_labels(ax.xaxis, 0) for ax in axes[-1, :])
    left = max([measure_tick_labels(ax.yaxis, 1) for ax in axes[1:, 0]] + [0.0])
    for ax in axes[-1, :]:
        ax.xaxis.set_label_coords(0.5, -(below + LABEL_GAP_IN) / PANEL_IN)
    for ax in axes[1:, 0]:
        ax.yaxis.set_label_coords(-(left + LABEL_GAP_IN) / PANEL_IN, 0.5)


def format_number(value, decimals):
    """ returns value with decimals, without the sign of a rounded zero """
    text = "{:.{}f}".format(value, decimals)
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def count_decimals(width):
    """ returns the decimals that show two significant digits of an interval's half-width """
    if not width > 0:
        return 2
    return int(np.clip(1 - np.floor(np.log10(width)), 0, MAX_DECIMALS))


def plot_corner(posteriors, path=None, quantities=None, labels=None, colors=None, view="pressure", nuisance=False,
                show_prior=True):
    """ corner plot of one Posterior or of several overlaid: 1 and 2 sigma contours, the prior (of the first) in the
    1D histograms, and over each the median and 68% interval of every run; * marks quantities derived from the
    sampled parameters. quantities: names of Posterior.calculate_quantities to show (default:
    find_corner_quantities, with view "pressure" or "vmr" for the gases and nuisance for the star's, the orbit's and
    the data's parameters); labels: one per posterior, for the legend """
    import corner
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    posteriors = make_list(posteriors)
    colors = list(colors or RUN_COLORS)
    values = [posterior.calculate_quantities() for posterior in posteriors]
    if quantities is None:
        quantities = find_corner_quantities(posteriors[0], view, nuisance)
    quantities = [name for name in quantities if all(name in run for run in values)]
    if not quantities:
        raise ValueError("the posteriors share none of the quantities to plot")
    n_quantities = len(quantities)
    retrieval = posteriors[0].retrieval
    prefixes = retrieval.prefixes if retrieval is not None and retrieval.companion is not None else ()
    axis_labels = [make_label(name, prefixes=prefixes) for name in quantities]
    derived = [any(name not in posterior.names for posterior in posteriors) for name in quantities]
    weights = [posterior.weights for posterior in posteriors]
    ranges = [(min(calculate_quantiles(run[name], w, RANGE_QUANTILES)[0] for run, w in zip(values, weights)),
               max(calculate_quantiles(run[name], w, RANGE_QUANTILES)[1] for run, w in zip(values, weights)))
              for name in quantities]

    # the runs, the first on top
    fig = None
    for run, w, color in list(zip(values, weights, colors))[::-1]:
        samples = np.array([run[name] for name in quantities]).T
        finite = np.all(np.isfinite(samples), axis=1) & (w > 0)
        fig = corner.corner(samples[finite], weights=w[finite], fig=fig, bins=N_BINS, range=ranges, smooth=SMOOTH,
                            levels=LEVELS, color=color, labels=axis_labels, label_kwargs=dict(fontsize=FONT["label"]),
                            max_n_ticks=N_TICKS, plot_datapoints=False, plot_density=False, fill_contours=True,
                            no_fill_contours=True, contourf_kwargs=dict(colors=[to_rgba(color, a) for a in FILL_ALPHA]),
                            contour_kwargs=dict(linewidths=1.3), hist_kwargs=dict(linewidth=2.2))
    # the size: fixed panels, room on top for the titles (the name over one line per run)
    title_in = (3.0 + 1.75 * (FONT["title"] + FONT["value"] * len(posteriors))) / 72.0
    margin = dict(MARGIN_IN, top=title_in + 0.25)
    width = margin["left"] + margin["right"] + PANEL_IN * (n_quantities + CORNER_SPACING * (n_quantities - 1))
    height = margin["bottom"] + margin["top"] + PANEL_IN * (n_quantities + CORNER_SPACING * (n_quantities - 1))
    fig.set_size_inches(width, height)
    fig.subplots_adjust(left=margin["left"] / width, right=1 - margin["right"] / width,
                        bottom=margin["bottom"] / height, top=1 - margin["top"] / height, wspace=CORNER_SPACING,
                        hspace=CORNER_SPACING)
    axes = np.array(fig.axes).reshape(n_quantities, n_quantities)
    for row in range(n_quantities):
        for column in range(row + 1):
            axes[row, column].xaxis.set_major_locator(make_inner_locator())
            if column < row:
                axes[row, column].yaxis.set_major_locator(make_inner_locator())
    for ax in axes.flat:
        ax.tick_params(labelsize=FONT["tick"])
        style_axes(ax)
    place_axis_labels(fig, axes)

    # the prior and the heights of the 1D histograms (probability per bin)
    prior = {}
    if show_prior and posteriors[0].retrieval is not None:
        prior = posteriors[0].retrieval.draw_prior(N_PRIOR_DRAWS, seed=0)
    for i, name in enumerate(quantities):
        edges = np.linspace(*ranges[i], N_BINS + 1)
        top = max(np.histogram(run[name][np.isfinite(run[name])], edges, weights=w[np.isfinite(run[name])])[0].max()
                  for run, w in zip(values, weights))
        if name in prior:
            probability = np.histogram(prior[name], edges)[0] / len(prior[name])
            axes[i, i].stairs(probability, edges, fill=True, color=PRIOR_COLOR, zorder=0)
            top = max(top, probability.max())
        axes[i, i].set_ylim(0, 1.1 * top)

    # the titles: the quantity (* if derived) over each run's median and 68% interval, in its color
    for i, name in enumerate(quantities):
        lines = []
        for run, w, color in list(zip(values, weights, colors))[::-1]:
            low, median, high = calculate_quantiles(run[name], w, PERCENTILES[1:4])
            decimals = count_decimals(0.5 * (high - low))
            lines.append(("${}^{{+{}}}_{{-{}}}$".format(format_number(median, decimals),
                                                        format_number(high - median, decimals),
                                                        format_number(median - low, decimals)), color, FONT["value"]))
        lines.append((re.sub(r"\s\([^()]*\)$", "", axis_labels[i]) + ("*" if derived[i] else ""), "k", FONT["title"]))
        offset = 3.0
        for text, color, size in lines:
            axes[i, i].annotate(text, (0.5, 1.0), xycoords="axes fraction", xytext=(0, offset),
                                textcoords="offset points", ha="center", va="bottom", color=color, fontsize=size)
            offset += 1.75 * size

    # the legend, in the empty upper right
    labels = list(labels or (["Posterior"] if len(posteriors) == 1 else
                             ["Run {}".format(k + 1) for k in range(len(posteriors))]))
    handles = [(Patch(color=color, alpha=BAND_ALPHA, lw=0), Line2D([], [], color=color, lw=2.2))
               for color in colors[:len(posteriors)]]
    if prior:
        handles.append(Patch(color=PRIOR_COLOR))
        labels.append("Prior")
    if any(derived):
        handles.append(Line2D([], [], ls="none"))
        labels.append("* Derived Quantity")
    legend_size = float(np.clip(8 + 2 * n_quantities, 12, 22))
    if n_quantities > 1:
        corner_box = axes[0, -1].get_position()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(corner_box.x1, corner_box.y1), frameon=False,
                   fontsize=legend_size, handlelength=2.4, borderaxespad=0, labelspacing=0.75, handletextpad=0.4)
    else:
        axes[0, 0].legend(handles, labels, loc="upper right", frameon=False, fontsize=legend_size, handletextpad=0.4)
    save_figure(fig, path)
    return fig
