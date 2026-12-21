""" band residuals with the fitted noise and baseline model """
import numpy as np


BASELINE_SIGMAS = 12.          # half-width of the quantile search in standard deviations
INTERVAL = (0.16, 0.5, 0.84)    # median and 68% interval


def calculate_band_depths(posterior, kind, *, baseline="mean", seed=0, planet=None):
    """ applies offsets and conditional baselines in observation order """
    dataset = posterior.get_dataset(kind)
    if dataset is None or kind not in posterior.blobs:
        return None
    theta = {**posterior.retrieval.values, **posterior.parameters}
    depths = np.asarray(posterior.blobs[kind], float) + dataset.noise.calculate_offsets(theta, len(posterior.theta))
    if getattr(dataset, "baseline_sigma_ppm", None) is not None and baseline != "prior":
        mean, covariance = dataset.conditional_offsets(depths, posterior.calculate_jitter(kind))
        if baseline == "draw":
            active = dataset.baseline_sigma_ppm > 0
            noise = np.random.default_rng(seed).normal(size=mean[..., active].shape)
            chol = np.linalg.cholesky(covariance[..., active, :][..., active])
            mean[..., active] += np.einsum("...ij,...j->...i", chol, noise)
        elif baseline != "mean":
            raise ValueError("baseline must be mean, prior or draw")
        depths += np.repeat(mean, len(dataset.primary), axis=-1)
    # The covariance conditions the offsets on both planets before selecting one.
    if planet is not None:
        index = posterior.retrieval.find_planet_index(planet)
        if kind == "transit":
            start = index * len(dataset.primary)
            return depths[:, start:start + len(dataset.primary)]
        if index != posterior.retrieval.system.eclipse_index:
            raise ValueError("eclipse data belong to another planet")
    return depths


def calculate_baseline_quantiles(posterior, levels=INTERVAL):
    """ returns Gaussian mixture quantiles of transit offsets [ppm], or absolute depth for legacy fits """
    from scipy.optimize import brentq
    from scipy.special import ndtr
    from ..io.legacy import LEGACY_DEPTH, LegacyTransit
    from ..parameters.planetary import DEFAULT_NAMES
    data = posterior.get_dataset("transit")
    if getattr(data, "baseline_sigma_ppm", None) is None:
        return {}
    depths = posterior.calculate_band_depths("transit", baseline="prior")
    mean, cov = data.conditional_offsets(depths, posterior.calculate_jitter("transit"))
    planet_names = posterior.retrieval.planet_names or DEFAULT_NAMES
    names = [f"baseline_{name}_ppm" for name in planet_names]
    if isinstance(posterior.retrieval.companion, LegacyTransit):
        mean[:, 1] += posterior.parameters.get(LEGACY_DEPTH, posterior.retrieval.values.get(LEGACY_DEPTH, 0.))
        names[1] = LEGACY_DEPTH
    valid = (posterior.weights > 0) & np.all(np.isfinite(mean), axis=-1)
    if not np.any(valid):
        return {}
    weights = posterior.weights[valid]
    weights /= weights.sum()
    std = np.broadcast_to(np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1)), mean.shape)
    result = {}
    for label, centers, widths in zip(names, mean[valid].T, std[valid].T):
        if not widths.any():
            continue

        def cdf(x):
            return float(np.dot(weights, ndtr((x - centers) / widths)))

        lo, hi = np.min(centers - BASELINE_SIGMAS * widths), np.max(centers + BASELINE_SIGMAS * widths)
        result[label] = np.array([brentq(lambda x: cdf(x) - q, lo, hi) for q in levels])
    return result


def calculate_jitter(posterior, kind):
    """ calculates the added white noise per band and sample """
    theta = {**posterior.retrieval.values, **posterior.parameters}
    return posterior.get_dataset(kind).noise.calculate_jitter(theta, len(posterior.theta))


def calculate_stored_loglike(posterior):
    """ calculates the likelihood of the stored band depths """
    loglike = np.zeros(len(posterior.theta))
    for kind in ("eclipse", "transit"):
        depths = posterior.calculate_band_depths(kind, baseline="prior")
        if depths is not None:
            loglike = loglike + posterior.get_dataset(kind).calculate_loglike(depths, posterior.calculate_jitter(kind))
    return loglike


def calculate_data_mismatch(posterior):
    """ returns the largest |log_l - calculate_stored_loglike()| over the samples with a finite ln L """
    finite = np.isfinite(posterior.log_l)
    with np.errstate(invalid="ignore"):
        difference = np.abs(posterior.calculate_stored_loglike() - posterior.log_l)[finite]
    return float(np.nanmax(difference)) if np.isfinite(difference).any() else np.inf


def calculate_chi2(posterior):
    """ returns the best-fit chi-squared and number of bands for each observation type """
    best, chi2 = int(np.argmax(posterior.log_l)), {}
    for kind in ("eclipse", "transit"):
        depths = posterior.calculate_band_depths(kind)
        if depths is None:
            continue
        dataset = posterior.get_dataset(kind)
        jitter = posterior.calculate_jitter(kind)
        value = dataset.calculate_chi2(depths[best], None if jitter is None else jitter[best])
        chi2[kind] = (float(value), len(dataset))
    return chi2
