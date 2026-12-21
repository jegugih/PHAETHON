"""Posterior eclipse and transit bands with observations, throughputs and intervals."""
import numpy as np

from .common import (
    BAND_ALPHA, DATA_COLOR, GRID_COLOR, NOTE_COLOR, PERCENTILES, RUN_COLORS, calculate_quantiles, make_list,
    save_figure, style_axes,
)

# spectra
MODEL_OFFSET = 0.035                    # band-averaged models beside a photometric point [fraction of the axis]
PHOTOMETRY_PAD = (1.45, 0.9)            # room below and above photometric bands alone [their wavelength span]
SPECTRUM_PAD = 0.03                     # room either side of spectra [their wavelength span]
BANDPASS_HEIGHT = 0.12                  # height of a filter's throughput curve [fraction of the axis]
LABEL_FONT = 9                          # size of the 68% and 95% labels [pt]
LABEL_ROOM = 1.4                        # they are written where the 68% interval is this many label heights high
LABEL_WIDTH = 2.8                       # width of a label [label heights]
LABEL_BOX = 1.3                         # height kept free for a label [label heights]
LABEL_MARGIN = 0.5                      # room kept either side of a label [label heights]
MODEL_COLORS = ("k", "0.55", "0.75")    # lines of the other forward models drawn over the posterior
MODEL_MARKER_COLORS = ("0.3", "0.7", "0.9")
SPECTRA_PANEL_IN = (7.5, 4.8)


def find_band_centers(dataset):
    """ returns the center wavelength [um] of each band """
    return np.array([0.5 * (band.lo + band.hi) for band in dataset.bands])


def find_panel_range(datasets):
    """ returns the wavelength range [um] of a panel: the bands of its datasets with room around them, more around
    photometry alone (for the spectrum beside it) """
    lower = min(band.lo for dataset in datasets for band in dataset.bands)
    upper = max(band.hi for dataset in datasets for band in dataset.bands)
    photometry = all(len(dataset) == 1 for dataset in datasets)
    below, above = PHOTOMETRY_PAD if photometry else (SPECTRUM_PAD, SPECTRUM_PAD)
    return max(lower - below * (upper - lower), 0.0), upper + above * (upper - lower)


def find_model_segments(posterior, kind):
    """ returns the stretches of bands that one model line joins, as indices into the model band depths: the bands of
    one dataset and data group (an offset breaks the model between groups), by wavelength """
    segments, first = [], 0
    for dataset in posterior.get_datasets(kind):
        centers = find_band_centers(dataset)
        for group in sorted(set(dataset.groups)):
            bands = np.flatnonzero(dataset.groups == group)
            segments.append(first + bands[np.argsort(centers[bands])])
        first += len(dataset)
    return segments


def find_half_maximum(band):
    """ returns the (lower, upper) wavelengths [um] where a band's throughput exceeds half its maximum (a top-hat
    band: its edges) """
    if band.throughput is None:
        return band.lo, band.hi
    wavelength, throughput = band.throughput
    above = wavelength[throughput >= 0.5 * throughput.max()]
    return above.min(), above.max()


def is_same_dataset(first, second):
    """ answers whether two Datasets hold the same bands and depths """
    return (len(first) == len(second) and np.array_equal(first.depth, second.depth)
            and np.array_equal(find_band_centers(first), find_band_centers(second)))


def plot_model_band(ax, wavelength, percentiles, color, layer):
    """ draws a posterior model: the 68% interval filled, the 95% bounds as thin lines, the median """
    ax.fill_between(wavelength, percentiles[1], percentiles[3], color=color, alpha=BAND_ALPHA, lw=0, zorder=2 + layer)
    for bound in (percentiles[0], percentiles[4]):
        ax.plot(wavelength, bound, color=color, lw=0.9, zorder=4 + layer)
    ax.plot(wavelength, percentiles[2], color=color, lw=2, zorder=5 + layer)


def label_percentiles(ax, wavelength, percentiles, datasets):
    """ writes 68% and 95% at the right end of a model's intervals and answers whether it did: only where the 68%
    interval is high enough for its label and no data point of the panel lies under the labels (call it once the
    panel has its limits) """
    height = LABEL_FONT * ax.figure.dpi / 72.0                     # of a label [pixels]
    to_pixels = ax.transData.transform
    right, lower95 = to_pixels((wavelength[-1], percentiles[0][-1]))
    lower68, upper68 = (to_pixels((wavelength[-1], percentiles[row][-1]))[1] for row in (1, 3))
    if upper68 - lower68 < LABEL_ROOM * height:
        return False
    # the labels' boxes [pixels]: 68% above the interval's lower bound, 95% below the outer one
    left = right - LABEL_WIDTH * height
    boxes = ((lower68, lower68 + LABEL_BOX * height), (lower95 - LABEL_BOX * height, lower95))
    for dataset in datasets:
        centers = find_band_centers(dataset)
        x = to_pixels(np.column_stack([centers, dataset.depth]))[:, 0]
        bottom = to_pixels(np.column_stack([centers, dataset.depth - dataset.err_lo]))[:, 1]
        top = to_pixels(np.column_stack([centers, dataset.depth + dataset.err_hi]))[:, 1]
        beside = (x > left - LABEL_MARGIN * height) & (x < right + LABEL_MARGIN * height)
        if any(np.any(beside & (top > low) & (bottom < high)) for low, high in boxes):
            return False
    for text, row, alignment in (("68%", 1, "bottom"), ("95%", 0, "top")):
        ax.annotate(text, (wavelength[-1], percentiles[row][-1]), xytext=(-3, 2 if alignment == "bottom" else -2),
                    textcoords="offset points", ha="right", va=alignment, fontsize=LABEL_FONT, color=NOTE_COLOR,
                    zorder=12)
    return True


def plot_bandpass(ax, band):
    """ draws a filter's throughput along the bottom of the panel, with its name; the panel keeps its depth range """
    bottom, top = ax.get_ylim()
    wavelength, throughput = band.throughput
    inside = (wavelength >= band.lo) & (wavelength <= band.hi)
    height = BANDPASS_HEIGHT * (top - bottom) * throughput[inside] / throughput[inside].max()
    ax.fill_between(wavelength[inside], bottom, bottom + height, color="0.75", lw=0, zorder=0)
    if band.name:
        ax.text(np.sum(wavelength[inside] * height) / np.sum(height), bottom + 0.035 * (top - bottom), str(band.name),
                ha="center", va="center", fontsize=8, color=NOTE_COLOR, zorder=1)
    ax.set_ylim(bottom, top)


def plot_data(ax, dataset, kind):
    """ draws a dataset; returns its legend handle. Photometry: a large point, the filter's half maximum as its
    wavelength error bar """
    centers = find_band_centers(dataset)
    photometry = len(dataset) == 1
    half = np.array([find_half_maximum(band) for band in dataset.bands]).T
    return ax.errorbar(centers, dataset.depth, yerr=[dataset.err_lo, dataset.err_hi],
                       xerr=[centers - half[0], half[1] - centers] if photometry else None, fmt="o", color="k",
                       mfc=DATA_COLOR if kind == "eclipse" else "w", mec="k", ms=10 if photometry else 4.5,
                       mew=1.3 if photometry else 0.8, elinewidth=2.0 if photometry else 1.0,
                       capsize=4 if photometry else 2, zorder=20)


def plot_spectra(posteriors, path=None, labels=None, colors=None, draws=None, n_draws=None, eclipse_um=None,
                 transit_um=None, models=None):
    """ the posterior model against the data, one panel per kind of data (eclipse, transit). Per run: along a
    spectrum, the median, 68% and 95% of the model band depths (with the data's offsets); beside a photometric point,
    the median with its 68% (thick) and 95% (thin) intervals. draws: True draws the eclipse spectrum at the model's
    own resolution from Posterior.calculate_draws(n_draws) in place of the band depths along spectra (default: if a
    run has saved draws; never with free eclipse offsets). eclipse_um, transit_um: wavelength ranges of the panels.
    labels: one per posterior. models: {label: Model} of other forward models to compare with, e.g. a bare rock
    (Planet.calculate_spectra with the data as its bands): their spectra dashed, their band depths beside the
    photometric points """
    import os
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    posteriors = make_list(posteriors)
    colors = list(colors or RUN_COLORS)
    labels = list(labels or (["Model"] if len(posteriors) == 1 else
                             ["Run {}".format(k + 1) for k in range(len(posteriors))]))
    kinds = [kind for kind in ("eclipse", "transit")
             if any(posterior.calculate_band_depths(kind) is not None for posterior in posteriors)]
    if not kinds:
        raise ValueError("the posteriors hold no model band depths and data (load_posterior(path, retrieval))")
    fig, axes = plt.subplots(1, len(kinds), squeeze=False,
                             figsize=(SPECTRA_PANEL_IN[0] * len(kinds), SPECTRA_PANEL_IN[1]))
    for ax, kind in zip(axes[0], kinds):
        # the runs that fitted data of this kind, and those datasets, each once
        runs = [(posterior, color, label, layer) for layer, (posterior, color, label)
                in enumerate(zip(posteriors, colors, labels)) if posterior.calculate_band_depths(kind) is not None]
        datasets = []
        for posterior, *_ in runs:
            datasets += [dataset for dataset in posterior.get_datasets(kind)
                         if not any(is_same_dataset(dataset, drawn) for drawn in datasets)]
        limits = (eclipse_um if kind == "eclipse" else transit_um) or find_panel_range(datasets)
        ax.set_xlim(*limits)
        handles, entries, labeled = [], [], None

        for run, (posterior, color, label, layer) in enumerate(runs):
            dataset, weights = posterior.get_dataset(kind), posterior.weights
            depths, centers = posterior.calculate_band_depths(kind), find_band_centers(dataset)
            percentiles = np.array([calculate_quantiles(column, weights, PERCENTILES) for column in depths.T]).T
            segments = find_model_segments(posterior, kind)
            single = [segment[0] for segment in segments if len(segment) == 1]
            # along spectra: the model at its own resolution (eclipse without offsets to add), else its band depths
            has_offsets = any(name in posterior.names for name in dataset.offset_names)
            saved = posterior.path is not None and os.path.exists(posterior.path + "_draws.npz")
            if kind == "eclipse" and not has_offsets and (draws or (draws is None and saved)):
                spectra = posterior.calculate_draws(n_draws)
                inside = (spectra["eclipse_wavelength"] >= limits[0]) & (spectra["eclipse_wavelength"] <= limits[1])
                fine = np.nanpercentile(spectra["eclipse_depth"][:, inside], 100 * np.array(PERCENTILES), axis=0)
                plot_model_band(ax, spectra["eclipse_wavelength"][inside], fine, color, layer)
                if run == 0:
                    labeled = (spectra["eclipse_wavelength"][inside], fine)
            else:
                lines = [segment for segment in segments if len(segment) > 1]
                for segment in lines:
                    plot_model_band(ax, centers[segment], percentiles[:, segment], color, layer)
                if run == 0 and lines:
                    reddest = max(lines, key=lambda segment: centers[segment[-1]])
                    labeled = (centers[reddest], percentiles[:, reddest])
            # beside photometric points: median, 68% (thick) and 95% (thin)
            shift = MODEL_OFFSET * (limits[1] - limits[0]) * (run // 2 + 1) * (1 if run % 2 == 0 else -1)
            for band in single:
                low95, low, median, high, high95 = percentiles[:, band]
                ax.errorbar(centers[band] + shift, median, yerr=[[median - low95], [high95 - median]], fmt="none",
                            ecolor=color, elinewidth=1.0, capsize=3, zorder=8 + layer)
                ax.errorbar(centers[band] + shift, median, yerr=[[median - low], [high - median]], fmt="s", color=color,
                            mec="k", ms=8, elinewidth=3, capsize=0, zorder=9 + layer)
            handles.append((Patch(color=color, alpha=BAND_ALPHA, lw=0),
                            Line2D([], [], color=color, lw=2, marker="s" if single else None, mfc=color, mec="k",
                                   ms=8)))
            entries.append(label + (" (Median, 68%, 95%)" if len(posteriors) == 1 else ""))

        # other forward models: the spectrum dashed, the band depths beside photometric points (the next free side)
        dataset = runs[0][0].get_dataset(kind)
        centers = find_band_centers(dataset)
        single = [segment[0] for segment in find_model_segments(runs[0][0], kind) if len(segment) == 1]
        side = len(runs)
        shift = MODEL_OFFSET * (limits[1] - limits[0]) * (side // 2 + 1) * (1 if side % 2 == 0 else -1)
        for number, (label, model) in enumerate((models or {}).items()):
            spectrum, depths = getattr(model, kind + "_spectrum", None), getattr(model, kind, None)
            if spectrum is None:
                continue
            line_color = MODEL_COLORS[number % len(MODEL_COLORS)]
            marker_color = MODEL_MARKER_COLORS[number % len(MODEL_MARKER_COLORS)]
            inside = (spectrum[0] >= limits[0]) & (spectrum[0] <= limits[1])
            ax.plot(spectrum[0][inside], spectrum[1][inside], ls="--", color=line_color, lw=1.8, zorder=7)
            marked = depths is not None and len(depths) == len(dataset) and bool(single)
            if marked:
                ax.plot(centers[single] + shift, np.asarray(depths)[single], "o", color=marker_color, mec="k", ms=8,
                        zorder=11)
            handles.append(Line2D([], [], ls="--", color=line_color, lw=1.8, marker="o" if marked else None,
                                  mfc=marker_color, mec="k", ms=8))
            entries.append(label)

        # the data, on top
        for dataset in datasets:
            handles.append(plot_data(ax, dataset, kind))
            entries.append(str(dataset.name))
        # an eclipse panel starts at zero depth unless something lies below; then the filters along its bottom
        if kind == "eclipse" and ax.dataLim.y0 >= 0:
            ax.set_ylim(bottom=0.0)
        for dataset in datasets:
            for band in dataset.bands:
                if band.throughput is not None:
                    plot_bandpass(ax, band)
        # the first run's intervals named at their right end, now that the panel has its limits; where the labels
        # have no room, the legend of overlaid runs names them
        if labeled is not None and not label_percentiles(ax, *labeled, datasets) and len(posteriors) > 1:
            handles.append((Patch(color="0.5", alpha=BAND_ALPHA, lw=0), Line2D([], [], color="0.4", lw=2)))
            entries.append("Median, 68%, 95%")
        ax.set_xlabel(r"Wavelength ($\mu$m)", fontsize=13)
        ax.set_ylabel("{} Depth (ppm)".format(kind.capitalize()), fontsize=13)
        ax.tick_params(labelsize=11.5)
        ax.grid(color=GRID_COLOR)
        ax.set_axisbelow(True)
        style_axes(ax)
        ax.legend(handles, entries, frameon=False, fontsize=10.5, handlelength=2.4, handletextpad=0.4)
    fig.tight_layout()
    save_figure(fig, path)
    return fig
