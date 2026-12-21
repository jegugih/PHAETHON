"""Temperature and convective layers of individual columns and posterior draws."""
import numpy as np

from .common import GRID_COLOR, RUN_COLORS, make_list, save_figure, style_axes

# profiles
DRAW_ALPHA = (0.15, 0.7)                # opacity of a draw's profile: 30 / number of draws, within these


def plot_profile(ax, pressure, temperature, convective, color, alpha=1.0, width=1.0, zorder=2):
    """ draws one T-P profile, its convective layers (HELIOS's marks) thick """
    layers = np.isfinite(pressure)
    pressure, temperature = pressure[layers], temperature[layers]
    ax.plot(temperature, pressure, color=color, lw=width, alpha=alpha, zorder=zorder)
    if convective is not None and np.any(np.isfinite(convective[layers])):
        marked = np.nan_to_num(convective[layers]) > 0
        ax.plot(np.where(marked, temperature, np.nan), pressure, color=color, lw=3.0 * width, alpha=alpha,
                solid_capstyle="butt", zorder=zorder)


def plot_profiles(posteriors, path=None, labels=None, colors=None, n_draws=None, best_fit=True):
    """ the dayside T-P profiles of posterior draws (Posterior.calculate_draws; n_draws: how many, default the saved
    ones or its own number), convective layers thick, with the best fit's profile and surface. labels: one per
    posterior """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    posteriors = make_list(posteriors)
    colors = list(colors or RUN_COLORS)
    labels = list(labels or (["Posterior Draws"] if len(posteriors) == 1 else
                             ["Run {}".format(k + 1) for k in range(len(posteriors))]))
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    handles, entries = [], []
    for posterior, color, label in zip(posteriors, colors, labels):
        draws = posterior.calculate_draws(n_draws)
        if "pressure" not in draws:
            raise ValueError("the model has no T-P profile (a bare rock)")
        alpha = float(np.clip(30.0 / len(draws["pressure"]), *DRAW_ALPHA))
        for row in range(len(draws["pressure"])):
            plot_profile(ax, draws["pressure"][row], draws["temperature"][row], draws["convective"][row], color,
                         alpha=alpha, width=0.8)
        handles.append(Line2D([], [], color=color, lw=1.2))
        entries.append(label)
        if best_fit:
            model = posterior.retrieval.calculate_model(posterior.find_best_fit()[0])
            if model is not None and model.pressure is not None:
                convective = None if model.convective is None else np.asarray(model.convective, float)
                plot_profile(ax, np.asarray(model.pressure, float), np.asarray(model.temperature, float), convective,
                             "k" if len(posteriors) == 1 else color, width=1.6, zorder=6)
                ax.plot(model.T_surface, model.pressure[0], "o", color="k" if len(posteriors) == 1 else color,
                        mec="k", ms=6, zorder=7)
                if len(posteriors) == 1:
                    handles.append(Line2D([], [], color="k", lw=1.6, marker="o", mec="k", ms=6))
                    entries.append("Best Fit, Surface")
    if best_fit and len(posteriors) > 1:
        handles.append(Line2D([], [], color="0.3", lw=1.6, marker="o", mec="k", ms=6))
        entries.append("Best Fit, Surface")
    handles.append(Line2D([], [], color="0.3", lw=4.5))
    entries.append("Convective")
    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Temperature (K)", fontsize=13)
    ax.set_ylabel("Pressure (bar)", fontsize=13)
    ax.tick_params(labelsize=11.5)
    ax.grid(color=GRID_COLOR)
    ax.set_axisbelow(True)
    style_axes(ax)
    ax.legend(handles, entries, frameon=False, fontsize=10.5, handletextpad=0.4)
    fig.tight_layout()
    save_figure(fig, path)
    return fig
