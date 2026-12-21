"""Abundance transforms, prior families and coverage fractions."""
import numpy as np


COVERAGE_SECTORS = ("cloud", "haze", "cloud_haze", "clear")     # the sectors of aerosols "partial", in cover_k order
X_MIN = 1e-30                             # Dirichlet compositions: mixing ratios below this are left out
CLR_X_MIN = 1e-12                         # CLR compositions: minimum mixing ratio (Benneke & Seager 2012)
CLR_VARIANTS = ("piette", "benneke_seager", "damiano")
DAMIANO_DRAWS = 4_000_000                 # draws of Damiano & Hu's (2021) prior function of a log-ratio
DAMIANO_BIN = 0.1                         # ... histogram bin width (centered log-ratio)
CLR_ACCEPTANCE_DRAWS = 4_000_000          # Monte Carlo draws of the accepted fraction of the B&S12 prior box
CLR_ACCEPTANCE_CHUNK = 500_000            # ... drawn in chunks of this many


def make_dirichlet_priors(gases, alpha=None, prefix="dir"):
    """ returns the priors of the stick-breaking fractions <prefix>_1..<prefix>_n-1 for a symmetric Dirichlet(alpha) on
    the shares of n gases (or other components; default alpha = 1/n) """
    n = len(gases)
    a = 1.0 / n if alpha is None else float(alpha)
    return {"{}_{}".format(prefix, k): ("beta", a, (n - k) * a) for k in range(1, n)}


def make_coverage_priors():
    """ returns the priors of cover_1..3: a flat Dirichlet (uniform on the simplex) over the four limb sectors of
    aerosols "partial" """
    return make_dirichlet_priors(COVERAGE_SECTORS, alpha=1.0, prefix="cover")


def convert_fractions_to_mixing_ratios(fractions):
    """ returns the mixing ratios x_1..x_n of stick-breaking fractions v_1..v_n-1 in [0, 1] """
    x, rest = [], 1.0
    for fraction in fractions:
        x.append(rest * fraction)
        rest = rest - x[-1]
    return x + [np.maximum(rest, 0.0)]


def calculate_clr_bounds(n, variant="piette", x_min=CLR_X_MIN):
    """ returns the bounds of the uniform priors on the centered log-ratios xi_i = ln(x_i / g(x)) of n gases (g the
    geometric mean of the mixing ratios x): those of Piette et al. (2022), or the smallest box around the region where
    all x_i >= x_min (Benneke & Seager 2012) """
    if variant == "piette":
        log_ratio = np.log(1.0 - n * x_min) - np.log(x_min)
        return -log_ratio / n, (n - 1.0) / n * log_ratio
    if variant == "benneke_seager":
        # lower: one gas at x_min, the others equal; upper: one gas at 1 - (n - 1) x_min, the others at x_min
        return ((n - 1.0) / n * (np.log(x_min) - np.log((1.0 - x_min) / (n - 1))),
                (n - 1.0) / n * (np.log(1.0 - (n - 1) * x_min) - np.log(x_min)))
    raise ValueError("variant must be one of {}".format(CLR_VARIANTS))


def calculate_damiano_prior(n, x_min=CLR_X_MIN, n_draws=DAMIANO_DRAWS, bin_width=DAMIANO_BIN, seed=0):
    """ returns (counts, edges), the histogram of Damiano & Hu's (2021, Sec. 2.2) prior function of a fitted gas's
    centered log-ratio: n - 1 mixing ratios log-uniform on [x_min, 1), sets with sum < 1 kept, the filler the rest """
    rng = np.random.default_rng(seed)
    log_ratios = []
    for start in range(0, n_draws, CLR_ACCEPTANCE_CHUNK):
        log_x = rng.uniform(np.log(x_min), 0.0, (min(CLR_ACCEPTANCE_CHUNK, n_draws - start), n - 1))
        rest = 1.0 - np.exp(log_x).sum(axis=1)
        log_all = np.c_[log_x[rest > 0], np.log(rest[rest > 0])]
        log_ratios.append((log_all - log_all.mean(axis=1, keepdims=True))[:, :-1].ravel())
    log_ratios = np.concatenate(log_ratios)
    edges = bin_width * np.arange(np.floor(log_ratios.min() / bin_width), np.ceil(log_ratios.max() / bin_width) + 1)
    return np.histogram(log_ratios, edges)[0], edges


def make_clr_priors(gases, variant="piette", x_min=CLR_X_MIN, filler=None):
    """ returns the priors of the centered log-ratios clr_<gas>: all n uniform within Piette et al.'s (2022) bounds;
    all but the filler's (default the last gas; its log-ratio is -sum) uniform on the region where all x_i >= x_min
    (Benneke & Seager 2012; Forward(clr_x_min=x_min) rejects the rest of the box, give
    PosteriorSampler(log_prior_acceptance=calculate_clr_log_acceptance(n, x_min))); or all but the filler's, each
    independently from Damiano & Hu's (2021) prior function (calculate_damiano_prior; Forward(clr_x_min=0)) """
    filler = list(gases)[-1] if filler is None else filler
    free = list(gases) if variant == "piette" else [g for g in gases if g != filler]
    if variant == "damiano":
        counts, edges = calculate_damiano_prior(len(gases), x_min)
        prior = ("histogram", [float(c) for c in counts], [float(e) for e in edges])
    else:
        prior = ("uniform",) + tuple(float(b) for b in calculate_clr_bounds(len(gases), variant, x_min))
    return {"clr_" + g: prior for g in free}


def convert_log_ratios_to_mixing_ratios(log_ratios):
    """ returns the mixing ratios x = exp(xi) / sum exp(xi) of the log-ratios xi (last axis) """
    xi = np.asarray(log_ratios, float)
    x = np.exp(xi - np.max(xi, axis=-1, keepdims=True))
    return x / np.sum(x, axis=-1, keepdims=True)


def calculate_clr_log_acceptance(n, x_min=CLR_X_MIN, n_draws=CLR_ACCEPTANCE_DRAWS, seed=0):
    """ returns ln P, P the fraction (Monte Carlo) of the Benneke & Seager (2012) prior box of n - 1 log-ratios
    where all n mixing ratios are >= x_min: ln Z of their prior is the sampler's ln Z - ln P """
    lower, upper = calculate_clr_bounds(n, "benneke_seager", x_min)
    rng = np.random.default_rng(seed)
    accepted = 0
    for start in range(0, n_draws, CLR_ACCEPTANCE_CHUNK):
        xi = rng.uniform(lower, upper, (min(CLR_ACCEPTANCE_CHUNK, n_draws - start), n - 1))
        x = convert_log_ratios_to_mixing_ratios(np.c_[xi, -xi.sum(axis=1)])
        accepted += int(np.count_nonzero(np.all(x >= x_min, axis=1)))
    return float(np.log(accepted / n_draws))


def clr_fractions(gases, values, minimum):
    """Evaluate one or many CLR compositions. Only derived-component priors impose a lower bound."""
    given = {gas: values["clr_" + gas] for gas in gases if "clr_" + gas in values}
    if len(given) < len(gases) - 1:
        raise ValueError("CLR requires at least all but one gas, got {}".format(sorted(given)))
    derived = -sum(given.values())
    columns = np.broadcast_arrays(*(given.get(gas, derived) for gas in gases))
    x = convert_log_ratios_to_mixing_ratios(np.stack(columns, axis=-1))
    threshold = minimum if len(given) < len(gases) else 0.
    return x, np.min(x, axis=-1) >= threshold


def fill_fractions(gases, fill):
    """Return the fixed proportions of the background gases."""
    fractions = fill if isinstance(fill, dict) else {fill: 1.}
    if (not fractions or not set(fractions).issubset(gases)
            or not all(np.isfinite(x) and x > 0 for x in fractions.values())
            or not np.isclose(sum(fractions.values()), 1., rtol=0., atol=1e-12)):
        raise ValueError("VMR fill must be a model gas or positive background fractions summing to one")
    return fractions


def composition_columns(gases, mode, values, fill=None, clr_x_min=None):
    """Resolve scalar or broadcastable parameters into gas fractions, bar, validity and optional partial pressures.

    Preserve gas order throughout. A missing gas is absent from the mapping and has zero abundance
    when expanding to a dense array. The HELIOS adapter handles fill markers and unit conversions.
    """
    if mode == "partial_pressures":
        partial = {g: 10. ** values["log_p_" + g] for g in gases if "log_p_" + g in values}
        total = sum(partial.values())
        valid = (total > 0) & np.isfinite(total)
        denominator = np.where(valid, total, 1.)
        return {g: p / denominator for g, p in partial.items()}, total, valid, partial

    total = 10. ** values["log_p_surf"]
    valid = (total > 0) & np.isfinite(total)
    if mode == "vmr":
        background = fill_fractions(gases, fill)
        x = {g: 10. ** values["log_x_" + g] for g in gases if g not in background and "log_x_" + g in values}
        rest = 1. - sum(x.values())
        x.update({g: weight * rest for g, weight in background.items()})
        return x, total, valid & (rest > 0.), None
    if mode == "dirichlet":
        fractions = [values[f"dir_{k}"] for k in range(1, len(gases))]
        for f in fractions:
            valid = valid & (f >= 0.) & (f <= 1.)
        x = dict(zip(gases, convert_fractions_to_mixing_ratios(fractions)))
    elif mode == "clr":
        abundances, allowed = clr_fractions(gases, values, CLR_X_MIN if clr_x_min is None else clr_x_min)
        valid = valid & allowed
        x = {g: abundances[..., i] for i, g in enumerate(gases)}
    else:
        raise ValueError(f"unknown composition {mode!r}")
    return x, total, valid, None
