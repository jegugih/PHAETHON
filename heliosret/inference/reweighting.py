""" importance sampling of a finished retrieval to a reference forward model (e.g. full opacity and vertical resolution
at the standard tolerance). theta_i: N equal-weight draws of the retrieval's posterior; L: the likelihood the sampler
saw there (its saved ln L); L_ref: the reference model's. The prior cancels, so the weights are w_i ~ L_ref / L (sum 1),
the evidence Z_ref = Z mean_i(L_ref / L), the effective sample size ESS = 1 / sum_i w_i^2, and the ln Z_ref error
sqrt((1 - ESS / N) / ESS) (Dax et al. 2023). k_hat, the shape of a generalized Pareto fit to the largest L_ref / L
(PSIS; Vehtari et al. 2024), flags heavy tails: the estimates hold for k_hat < min(1 - 1 / log10 N, 0.7). """
import os
import json
import time
import hashlib
import numpy as np

PARETO_SCALE_PRIOR = 3.0        # Zhang & Stephens (2009): scale of their profile grid in units of the first quartile
PARETO_PRIOR_DRAWS = 10.0       # weight (in draws) of the weak prior on k_hat, centered on 0.5 (Vehtari et al. 2024)
SAVE_EVERY = 10                 # reference runs between saves of an unfinished reweighting


def draw_posterior_indices(log_w, n_draws, seed=None):
    """ returns the indices of n_draws equal-weight draws of samples with log weights log_w (systematic resampling,
    shuffled, so that any first part is a random subset) """
    weights = np.exp(np.asarray(log_w, float) - np.max(log_w))
    cumulative = np.cumsum(weights / weights.sum())
    rng = np.random.default_rng(seed)
    positions = (rng.uniform() + np.arange(n_draws)) / n_draws
    return rng.permutation(np.minimum(np.searchsorted(cumulative, positions), len(cumulative) - 1))


def fit_generalized_pareto(exceedances):
    """ returns the shape k and scale sigma of a generalized Pareto fit to positive exceedances (Zhang & Stephens 2009,
    with the weak prior on k of Vehtari et al. 2024) """
    x = np.sort(np.asarray(exceedances, float))
    n = len(x)
    n_grid = 30 + int(np.sqrt(n))
    # profile grid of theta = k / sigma, and the posterior mean of theta over it
    theta = 1.0 / x[-1] + (1.0 - np.sqrt(n_grid / (np.arange(1, n_grid + 1) - 0.5))) / (
        PARETO_SCALE_PRIOR * x[int(n / 4 + 0.5) - 1])
    k = np.log1p(-theta[:, None] * x).mean(axis=1)
    profile = n * (np.log(-theta / k) - k - 1.0)
    with np.errstate(over="ignore"):
        grid_weights = 1.0 / np.exp(profile - profile[:, None]).sum(axis=1)
    theta_mean = np.sum(theta * grid_weights) / np.sum(grid_weights)
    k_hat = np.log1p(-theta_mean * x).mean()
    sigma = -k_hat / theta_mean
    return (n * k_hat + 0.5 * PARETO_PRIOR_DRAWS) / (n + PARETO_PRIOR_DRAWS), sigma


def calculate_pareto_k(log_ratio):
    """ returns k_hat of the M = min(N / 5, 3 N^1/2) largest of N importance ratios exp(log_ratio), from their excess
    over the next largest (-inf if they are equal, nan below 10 finite ratios) """
    log_ratio = np.sort(np.asarray(log_ratio, float)[np.isfinite(log_ratio)])
    n = len(log_ratio)
    if n < 10:
        return np.nan
    n_tail = int(np.ceil(min(0.2 * n, 3.0 * np.sqrt(n))))
    ratio = np.exp(log_ratio - log_ratio[-1])
    exceedances = ratio[-n_tail:] - ratio[-n_tail - 1]
    exceedances = exceedances[exceedances > 0]
    if len(exceedances) < 3:
        return -np.inf
    return fit_generalized_pareto(exceedances)[0]


def calculate_pareto_k_threshold(n_draws):
    """ returns the k_hat below which the estimates of n_draws importance-sampling draws hold (Vehtari et al. 2024) """
    return min(1.0 - 1.0 / np.log10(n_draws), 0.7)


def calculate_weighted_quantiles(values, weights, levels):
    """ returns the quantiles at levels of values with weights (sum 1) """
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) - 0.5 * weights[order]
    return np.interp(levels, cumulative, values[order])


class Reweighting:
    """ reference-model ln L at N equal-weight draws (indices into the saved posterior) of a retrieval with ln L log_l
    and ln Z log_z there: weights, efficiency, ln Z_ref and k_hat. blobs: the reference model's blobs; retrieval_blobs:
    the retrieval's at the same draws """

    def __init__(self, names, indices, theta, log_l, log_l_reference, log_z, blobs=None, retrieval_blobs=None,
                 key=None):
        self.names, self.indices, self.theta = list(names), np.asarray(indices), np.asarray(theta, float)
        self.key = key                          # of the reference and the draws (make_reweighting_key)
        self.log_l, self.log_l_reference = np.asarray(log_l, float), np.asarray(log_l_reference, float)
        self.log_z, self.blobs, self.retrieval_blobs = float(log_z), dict(blobs or {}), dict(retrieval_blobs or {})
        self.log_ratio = self.log_l_reference - self.log_l
        finite = np.isfinite(self.log_ratio)
        if not finite.any():
            raise RuntimeError("no reference run gave a finite ln L")
        # a failed reference run counts as L_ref = 0
        self.n_failed = int(np.sum(~finite))
        largest = self.log_ratio[finite].max()
        ratio = np.where(finite, np.exp(np.where(finite, self.log_ratio, 0.0) - largest), 0.0)
        self.weights = ratio / ratio.sum()
        self.effective_sample_size = 1.0 / np.sum(self.weights ** 2)
        self.efficiency = self.effective_sample_size / len(ratio)
        # Z_ref / Z = mean of L_ref / L over the draws
        self.log_z_reference = self.log_z + largest + np.log(np.mean(ratio))
        self.log_z_reference_error = np.sqrt(max(1.0 - self.efficiency, 0.0) / self.effective_sample_size)
        self.pareto_k = calculate_pareto_k(self.log_ratio)
        self.pareto_k_threshold = calculate_pareto_k_threshold(len(ratio))

    def calculate_quantiles(self, levels=(0.16, 0.5, 0.84), reweighted=True):
        """ returns the quantiles of every parameter over the draws, reweighted or not, shape (parameters, levels) """
        weights = self.weights if reweighted else np.full(len(self.weights), 1.0 / len(self.weights))
        return np.array([calculate_weighted_quantiles(column, weights, levels) for column in self.theta.T])

    def calculate_candidate_efficiency(self, log_l_candidate):
        """ returns the ESS / N a retrieval with likelihood L_c (ln L_c at these draws) would give for the reference,
        1 / (E_ref[r] E_ref[1 / r]) with r = L_ref / L_c over the reweighted draws (ESS / N itself for L_c = L), and the
        reference posterior mass where L_c = 0, which that retrieval cannot sample """
        log_r = self.log_l_reference - np.asarray(log_l_candidate, float)
        lost = (self.weights > 0) & (log_r == np.inf)
        valid = (self.weights > 0) & np.isfinite(log_r)
        log_w = np.log(self.weights[valid] / self.weights[valid].sum())
        log_efficiency = -np.logaddexp.reduce(log_w + log_r[valid]) - np.logaddexp.reduce(log_w - log_r[valid])
        return float(np.exp(log_efficiency)), float(self.weights[lost].sum())

    def calculate_candidate_efficiency_error(self, log_l_candidate, n_resamples=1000, seed=None):
        """ returns the bootstrap standard deviation of calculate_candidate_efficiency's ESS / N: the draws resampled
        with replacement, their weights renormalized (with heavy-tailed weights, flagged by k_hat, only the central
        scatter) """
        log_r = self.log_l_reference - np.asarray(log_l_candidate, float)
        valid = np.flatnonzero((self.weights > 0) & np.isfinite(log_r))
        resampled = np.random.default_rng(seed).choice(valid, size=(n_resamples, len(valid)))
        log_w = np.log(self.weights[resampled])
        log_w -= np.logaddexp.reduce(log_w, axis=1)[:, None]
        log_efficiency = (-np.logaddexp.reduce(log_w + log_r[resampled], axis=1)
                          - np.logaddexp.reduce(log_w - log_r[resampled], axis=1))
        return float(np.std(np.exp(log_efficiency)))

    def get_summary(self):
        """ returns the summary: ln L differences, ESS, k_hat, ln Z, band-depth differences, parameter shifts """
        finite = np.isfinite(self.log_ratio)
        ratio = self.log_ratio[finite]
        lines = ["{} draws, {} failed reference runs; ln L_ref - ln L {:+.3f} +- {:.3f} (range {:+.3f} to {:+.3f})"
                 .format(len(self.log_ratio), self.n_failed, ratio.mean(), ratio.std(), ratio.min(), ratio.max()),
                 "ESS {:.0f}: ESS / N {:.4f} +- {:.4f} (bootstrap); k_hat {:.2f} (reliable below {:.2f}); ln Z {:.2f} "
                 "-> {:.2f} +- {:.2f}".format(self.effective_sample_size, self.efficiency,
                                              self.calculate_candidate_efficiency_error(self.log_l, seed=0),
                                              self.pareto_k, self.pareto_k_threshold, self.log_z, self.log_z_reference,
                                              self.log_z_reference_error)]
        if self.n_failed:
            # a failed reference run counts as L_ref = 0: what the estimates are without those draws
            valid = np.exp(ratio - ratio.max())
            lines.append("the failed reference runs count as L_ref = 0; without those draws: ESS / N {:.4f}, ln Z "
                         "{:.2f}".format(valid.sum() ** 2 / np.sum(valid ** 2) / len(valid),
                                         self.log_z + ratio.max() + np.log(valid.mean())))
        # band depths: reference - retrieval at the same draws
        for name in ("eclipse", "transit"):
            if name in self.blobs and name in self.retrieval_blobs:
                reference, retrieval = np.asarray(self.blobs[name]), np.asarray(self.retrieval_blobs[name])
                difference = (reference - retrieval)[finite]
                lines.append("{} band depths, reference - retrieval: mean {:+.2f} ppm, rms {:.2f} ppm, max |.| {:.2f} "
                             "ppm".format(name, np.mean(difference), np.sqrt(np.mean(difference ** 2)),
                                          np.max(np.abs(difference))))
        # medians and 68% intervals of the draws, before and after reweighting; shifts in units of the half-interval
        lines.append("parameter        draws                       reweighted                  shift")
        for name, (low, median, high), (low_ref, median_ref, high_ref) in zip(
                self.names, self.calculate_quantiles(reweighted=False), self.calculate_quantiles()):
            lines.append("  {:<14} {:<27} {:<27} {:+.2f} sigma".format(
                name, "{:.4g} +{:.3g} -{:.3g}".format(median, high - median, median - low),
                "{:.4g} +{:.3g} -{:.3g}".format(median_ref, high_ref - median_ref, median_ref - low_ref),
                (median_ref - median) / (0.5 * (high - low)) if high > low else 0.0))
        return "\n".join(lines)

    def save(self, path):
        """ writes the reweighting to path (.npz) """
        np.savez(path, names=np.array(self.names), indices=self.indices, theta=self.theta, log_l=self.log_l,
                 log_l_reference=self.log_l_reference, weights=self.weights, log_z=self.log_z,
                 log_z_reference=self.log_z_reference, log_z_reference_error=self.log_z_reference_error,
                 effective_sample_size=self.effective_sample_size, pareto_k=self.pareto_k,
                 key="" if self.key is None else self.key,
                 **{"blob_" + name: value for name, value in self.blobs.items()},
                 **{"retrieval_blob_" + name: value for name, value in self.retrieval_blobs.items()})


def load_reweighting(path):
    """ returns the Reweighting saved by Reweighting.save """
    with np.load(path) as saved:
        blobs, retrieval_blobs = {}, {}
        for key in saved.files:
            if key.startswith("blob_"):
                blobs[key[len("blob_"):]] = saved[key]
            elif key.startswith("retrieval_blob_"):
                retrieval_blobs[key[len("retrieval_blob_"):]] = saved[key]
        return Reweighting([str(name) for name in saved["names"]], saved["indices"], saved["theta"], saved["log_l"],
                           saved["log_l_reference"], saved["log_z"], blobs, retrieval_blobs,
                           str(saved["key"]) or None if "key" in saved.files else None)


def make_reweighting_key(retrieval, theta, log_l):
    """ returns a key of a reference (a Retrieval: its set-up; a PosteriorSampler or another object with
    calculate_loglike: its class, and its priors, treatment of non-converged runs and engine class if it has them)
    and of the draws it is run at (their parameters and ln L) """
    if hasattr(retrieval, "get_description"):
        setup = retrieval.get_description()
    else:
        setup = [type(retrieval).__name__, getattr(retrieval, "parameters", None),
                 getattr(retrieval, "nonconverged", None), type(getattr(retrieval, "forward", None)).__name__]
    return hashlib.sha1(json.dumps(setup, sort_keys=True, default=str).encode()
                        + np.ascontiguousarray(theta).tobytes() + np.ascontiguousarray(log_l).tobytes()).hexdigest()


def run_reweighting(retrieval, posterior_path, n_draws, seed=None, out_path=None, verbose=True):
    """ returns the Reweighting of a saved posterior (<run>_posterior.npz) to the forward model of retrieval (the
    reference: a Retrieval, e.g. retrieval.copy(model.copy(criterion=1e-8)), or a PosteriorSampler), from n_draws
    equal-weight draws; with out_path, finished runs are saved next to it (_partial) and reused when the same
    reweighting (the same reference at the same draws, make_reweighting_key) is run again """
    reference = retrieval
    retrieval = getattr(retrieval, "sampler", retrieval)
    with np.load(posterior_path) as posterior:
        log_z = posterior["log_z"]
        names = [str(name) for name in posterior["names"]]
        theta = np.array([posterior["param_" + name] for name in names]).T
        log_l = posterior["log_l"]
        indices = draw_posterior_indices(posterior["log_w"], n_draws, seed)
        retrieval_blobs = {name: posterior["blob_" + name][indices] for name in np.dtype(retrieval.blobs_dtype).names
                           if "blob_" + name in posterior.files}
    log_l_reference = np.full(n_draws, np.nan)
    blobs = np.zeros(n_draws, dtype=retrieval.blobs_dtype)
    done = np.zeros(n_draws, bool)
    # an unfinished reweighting of the same draws to the same reference
    key = make_reweighting_key(reference, theta[indices], log_l[indices])
    partial_path = None if out_path is None else os.path.splitext(out_path)[0] + "_partial.npz"
    if partial_path is not None and os.path.exists(partial_path):
        with np.load(partial_path) as saved:
            if ("key" in saved.files and str(saved["key"]) == key and np.array_equal(saved["indices"], indices)
                    and "names" in saved.files and list(saved["names"]) == names):
                previous = saved["blobs"]
                if previous.dtype == blobs.dtype:
                    log_l_reference, blobs, done = saved["log_l_reference"], previous, saved["done"]
    # one reference run per distinct sample; repeated draws reuse it
    finished = {int(indices[j]): j for j in np.flatnonzero(done)}
    t_start, n_runs = time.time(), 0
    for j in np.flatnonzero(~done):
        index = int(indices[j])
        if index in finished:
            log_l_reference[j], blobs[j], done[j] = log_l_reference[finished[index]], blobs[finished[index]], True
            continue
        loglike_and_blobs = retrieval.calculate_loglike({name: float(theta[index, k]) for k, name in enumerate(names)})
        log_l_reference[j], blobs[j], done[j] = loglike_and_blobs[0], tuple(loglike_and_blobs[1:]), True
        finished[index] = j
        n_runs += 1
        if n_runs % SAVE_EVERY:
            continue
        if partial_path is not None:
            # written whole, then moved into place
            temporary_path = partial_path[:-len(".npz")] + "_writing.npz"
            np.savez(temporary_path, key=key, names=names, indices=indices, log_l_reference=log_l_reference, blobs=blobs,
                     done=done)
            os.replace(temporary_path, partial_path)
        if verbose:
            difference = (log_l_reference - log_l[indices])[done]
            difference = difference[np.isfinite(difference)]
            print("{} / {} draws, {:.1f} s per run; ln L_ref - ln L {:+.3f} +- {:.3f}".format(
                int(done.sum()), n_draws, (time.time() - t_start) / n_runs,
                np.mean(difference) if len(difference) else np.nan,
                np.std(difference) if len(difference) else np.nan), flush=True)
    if partial_path is not None and os.path.exists(partial_path):
        os.remove(partial_path)
    return Reweighting(names, indices, theta[indices], log_l[indices], log_l_reference, log_z,
                       {name: blobs[name] for name in blobs.dtype.names}, retrieval_blobs, key)
