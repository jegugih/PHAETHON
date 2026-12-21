""" the posterior of a retrieval: weighted samples, the evidence and the model's outputs at the samples (the band
depths, T_surface, f), with summaries, derived quantities, the spectra and profiles of posterior draws, and the plots.
Retrieval.run() returns one; load_posterior reads one from the files of a run. """
import os
import json
import hashlib
import numpy as np

from .parameters import describe_parameter
from .retrieval import make_retrieval, format_prior, convert_to_prior
from .inference.reweighting import (
    calculate_weighted_quantiles, draw_posterior_indices, load_reweighting, make_reweighting_key, run_reweighting,
)
from .inference.tuning import read_tuning, format_changes

from .diagnostics import predictions, residuals, validation
from .diagnostics.predictions import N_DRAWS, REPORT_EVERY, extract_draw
from .diagnostics.residuals import INTERVAL
from .diagnostics.validation import N_VALIDATION

DERIVED_BLOBS = ("T_surface", "f")      # model outputs shown as derived quantities


class Posterior:
    """ weighted posterior samples: theta (samples, parameters) in the order of names, log weights log_w, ln L log_l,
    ln Z log_z, and blobs, the model's outputs at the samples: eclipse and transit (band depths [ppm] without the
    data's offsets), T_surface [K], f, T_scale, converged, residual, runtime [s]. retrieval: the Retrieval that was
    run (derived quantities, spectra and the data in the plots need it); path: the run's files without their endings;
    config: the notes given to Retrieval.run; tuning: the tuning of the run's numerical settings (Retrieval.tune), if
    it had one; validation: the Reweighting to the reference model (validate), once made """

    def __init__(self, names, theta, log_w, log_l, log_z, blobs=None, priors=None, n_like=None, n_eff=None,
                 wall_time=None, retrieval=None, path=None, config=None):
        self.names, self.theta = [str(name) for name in names], np.asarray(theta, float)
        self.log_w, self.log_l, self.log_z = np.asarray(log_w, float), np.asarray(log_l, float), float(log_z)
        self.blobs, self.priors = dict(blobs or {}), dict(priors or {})
        self.n_like, self.n_eff, self.wall_time = n_like, n_eff, wall_time
        self.retrieval, self.path, self.config = retrieval, path, dict(config or {})
        self.tuning = self.validation = None

    @property
    def weights(self):
        weights = np.exp(self.log_w - self.log_w.max())
        return weights / weights.sum()

    @property
    def parameters(self):
        """ {name: values at the samples} of the sampled parameters """
        return {name: self.theta[:, column] for column, name in enumerate(self.names)}

    def get_sample(self, index):
        """ returns {name: value} of the sample of an index """
        return {name: float(self.theta[index, column]) for column, name in enumerate(self.names)}

    def draw_indices(self, n_draws, seed=None):
        """ returns the indices of n_draws equal-weight draws """
        return np.random.default_rng(seed).choice(len(self.theta), n_draws, p=self.weights)

    def calculate_quantiles(self, levels=INTERVAL):
        """ returns the weighted quantiles of every parameter, shape (parameters, levels) """
        weights = self.weights
        return np.array([calculate_weighted_quantiles(column, weights, levels) for column in self.theta.T])

    def calculate_quantities(self):
        """ returns {name: values at the samples} of the sampled parameters and of what follows from them: for an
        atmosphere log_p_<gas> [bar], log_x_<gas>, log_p_surf [bar] and mu [g mol^-1] (Retrieval.calculate_quantities),
        and the model's T_surface [K] and f """
        quantities = (dict(self.parameters) if self.retrieval is None
                      else self.retrieval.calculate_quantities(self.parameters))
        # the model's outputs, where it has them (a bare rock fitted to a transit alone: no T_surface)
        prefixes = self.retrieval.prefixes if self.retrieval and self.retrieval.planet_names else ("",)
        fields = [prefix + field for prefix in prefixes for field in DERIVED_BLOBS]
        blobs = {name: np.asarray(self.blobs[name], float) for name in fields if name in self.blobs}
        quantities.update({name: values for name, values in blobs.items() if np.isfinite(values).any()})
        return quantities

    def calculate_quantity_quantiles(self, levels=INTERVAL):
        """ returns {name: weighted quantiles} of calculate_quantities, over the samples where the quantity is
        finite """
        weights, quantiles = self.weights, {}
        for name, values in self.calculate_quantities().items():
            finite = np.isfinite(values) & (weights > 0)
            quantiles[name] = calculate_weighted_quantiles(values[finite], weights[finite] / weights[finite].sum(),
                                                           levels)
        if self.retrieval is not None and "transit" in self.blobs:
            quantiles.update(self.calculate_baseline_quantiles(levels))
        return quantiles

    def find_best_fit(self):
        """ returns {name: value} of the sample with the highest ln L, and that ln L """
        best = int(np.argmax(self.log_l))
        return self.get_sample(best), float(self.log_l[best])

    def get_dataset(self, kind):
        """ returns the eclipse or transit data of the retrieval as one Dataset, None without them """
        return None if self.retrieval is None else getattr(self.retrieval, kind)

    def get_datasets(self, kind):
        """ returns the eclipse or transit Datasets of the retrieval, in the order of the model band depths """
        from .data import MultiplanetTransit
        datasets = []
        for dataset in (() if self.retrieval is None else self.retrieval.datasets):
            if dataset.kind == kind:
                datasets.extend((dataset.primary, dataset.companion) if isinstance(dataset, MultiplanetTransit) else (dataset,))
        return datasets

    def calculate_band_depths(self, kind, *, baseline="mean", seed=0, planet=None):
        """ returns the model band depths [ppm] (samples, bands) of kind "eclipse" or "transit" as they are compared
        with the data, including group offsets. For marginalized multiplanet baselines choose "mean" (conditional
        means), "draw" (one conditional pair per sample) or "prior" (before fitting the two offsets).
        Give a planet name to select its bands after applying both planets' corrections. """
        return residuals.calculate_band_depths(self, kind, baseline=baseline, seed=seed, planet=planet)

    def calculate_baseline_quantiles(self, levels=INTERVAL):
        """ returns Gaussian mixture quantiles of transit offsets [ppm], or absolute depth for legacy fits """
        return residuals.calculate_baseline_quantiles(self, levels)

    def calculate_jitter(self, kind):
        """ returns the white noise [ppm] (samples, bands) of the jitter_<kind> and jitter_<group> parameters of the
        data of a kind, sampled or fixed, added in quadrature; None without them """
        return residuals.calculate_jitter(self, kind)

    def calculate_stored_loglike(self):
        """ returns ln L (samples,) of the stored band depths against the retrieval's data, with the samples' offsets
        and white noise: log_l again if the data are those the run was fitted to """
        return residuals.calculate_stored_loglike(self)

    def calculate_data_mismatch(self):
        """ returns the largest |log_l - calculate_stored_loglike()| over the samples with a finite ln L: 0 within
        rounding if the retrieval's data are those the run was fitted to """
        return residuals.calculate_data_mismatch(self)

    def make_key(self):
        """ returns a key of the samples and of the retrieval's set-up: what was computed for another posterior or
        with another model or data is not read back for this one """
        setup = "" if self.retrieval is None else json.dumps(self.retrieval.get_description(), sort_keys=True,
                                                             default=str)
        digest = hashlib.sha1(json.dumps(list(self.names)).encode())
        for array in (self.theta, self.log_l, self.log_w):
            digest.update(np.ascontiguousarray(array))
        digest.update(setup.encode())
        return digest.hexdigest()

    def calculate_chi2(self):
        """ returns {kind: (chi^2, number of bands)} of the best fit's band depths against the data, with the data's
        errors (the upper one where the model lies above the data) """
        return residuals.calculate_chi2(self)

    def get_summary(self):
        """ returns the evidence, the best fit, and the median and 68% interval of every sampled parameter and derived
        quantity """
        run = ["ln Z = {:.2f}".format(self.log_z)]
        if self.n_like is not None:
            run.append("{:.0f} likelihood calls".format(self.n_like))
        if self.n_eff is not None:
            run.append("effective sample size {:.0f}".format(self.n_eff))
        if self.wall_time is not None and np.isfinite(self.wall_time):
            run.append("{:.2f} h".format(self.wall_time / 3600.0))
        lines = [", ".join(run)]
        if self.tuning is not None:
            chosen = self.tuning["candidates"][self.tuning["chosen"]]
            lines.append("tuned settings: {} (forecast ESS / N {:.4f} for the reference model)".format(
                format_changes(chosen["changes"]), chosen["efficiency"]))
        if self.validation is not None:
            validation = self.validation
            lines.append("validation, {} draws to the reference model: ln Z = {:.2f} +- {:.2f}, ESS / N {:.4f}, "
                         "k_hat {:.2f} (reliable below {:.2f}), {} failed".format(
                             len(validation.indices), validation.log_z_reference, validation.log_z_reference_error,
                             validation.efficiency, validation.pareto_k, validation.pareto_k_threshold,
                             validation.n_failed))
        best_fit = "best fit: ln L = {:.2f}".format(self.find_best_fit()[1])
        for kind, (chi2, n_bands) in self.calculate_chi2().items():
            best_fit += "; {} chi2 = {:.2f} ({} band{})".format(kind, chi2, n_bands, "" if n_bands == 1 else "s")
        lines.append(best_fit)
        quantiles = self.calculate_quantity_quantiles()
        width = max(len(name) for name in quantiles) + 1
        row = "{:<{}} {:>11} {:>10} {:>10}  {}"
        lines.append(row.format("parameter", width, "median", "+", "-", "prior"))
        for derived in (False, True):
            for name, (low, median, high) in quantiles.items():
                if (name not in self.names) != derived:
                    continue
                prior = "derived" if derived else (format_prior(self.priors[name]) if name in self.priors else "")
                lines.append(row.format(name + ("*" if derived else ""), width, "{:.5g}".format(median),
                                        "{:.3g}".format(high - median), "{:.3g}".format(median - low), prior))
        if any(name not in self.names for name in quantiles):
            lines.append("* derived from the sampled parameters, or an output of the model")
        return "\n".join(lines)

    def __repr__(self):
        return self.get_summary()

    def describe_quantity(self, name):
        """ returns the meaning of a sampled parameter or derived quantity """
        prefixes = self.retrieval.prefixes if self.retrieval and self.retrieval.companion else ()
        return describe_parameter(name, prefixes)

    # ------------------------------------------------------------------ validation against the reference model
    def validate(self, n_draws=N_VALIDATION, seed=1, reference=None, verbose=True):
        """ importance sampling of the posterior to the reference model (heliosret.reweighting): the reference at
        n_draws equal-weight draws gives the evidence ln Z_ref and the weights of the draws for the reference
        posterior, with ESS / N and k_hat telling whether the retrieval's settings were good enough. Returns the
        Reweighting (get_summary, weights, log_z_reference, calculate_quantiles), kept as validation and in
        get_summary. A tabulated bare rock is checked against direct integration. With direct integration
        there is no further reference. Written to <path>_validation.npz and read from there for the same draws
        and reference; an interrupted validation continues. reference: a Retrieval, or a dict of changes of the
        reference model (Retrieval.make_reference), e.g. dict(sampling_opacity_dir=...); default: that model """
        return validation.validate(self, load_reweighting, n_draws, seed, reference, verbose)

    # ------------------------------------------------------------------ spectra and profiles of posterior draws
    def calculate_draws(self, n_draws=None, seed=0, verbose=True, *, planet=None):
        """ returns the model at n_draws equal-weight posterior draws, as a dict: index (of the samples),
        eclipse_wavelength [um] and eclipse_depth [ppm] (draws, wavelengths), transit_wavelength and transit_depth
        likewise, eclipse_bands and transit_bands [ppm] (draws, bands: the band depths, as the blobs), pressure
        [bar], temperature [K] and convective (draws, layers, bottom up; nan beyond a draw's layers), T_surface [K];
        nan rows for draws whose model failed. Written to <path>_draws.npz and read from there when asked for the
        same draws of the same samples and set-up again (make_key). Unverified legacy caches are recomputed.
        n_draws None: the saved draws, else N_DRAWS new ones. Give a planet name to get only its
        bands, spectra and profiles. By default both sets of bands accompany the primary's profiles. """
        return predictions.calculate_draws(self, n_draws, seed, verbose, planet=planet)

    # ------------------------------------------------------------------ plots (heliosret.plot)
    def plot_corner(self, path=None, **options):
        """ draws the corner plot of the posterior (heliosret.plot.plot_corner); returns the figure """
        from .plot import plot_corner
        return plot_corner(self, path=path, **options)

    def plot_spectra(self, path=None, **options):
        """ draws the posterior model against the data (heliosret.plot.plot_spectra); returns the figure """
        from .plot import plot_spectra
        return plot_spectra(self, path=path, **options)

    def plot_profiles(self, path=None, **options):
        """ draws the T-P profiles of posterior draws (heliosret.plot.plot_profiles); returns the figure """
        from .plot import plot_profiles
        return plot_profiles(self, path=path, **options)


def load_posterior(path, retrieval=None):
    """ returns the Posterior of a run: path is the one given to Retrieval.run (or its <path>_posterior.npz).
    retrieval: the Retrieval that was run; default: rebuilt from the description saved with the run """
    file_path = path if path.endswith(".npz") else path + "_posterior.npz"
    path = file_path[:-len("_posterior.npz")] if file_path.endswith("_posterior.npz") else file_path[:-len(".npz")]
    with np.load(file_path) as saved:
        names = [str(name) for name in saved["names"]]
        description = json.loads(str(saved["description"])) if "description" in saved.files else None
        if retrieval is None and description is not None:
            retrieval = make_retrieval(description)
        priors = {name: convert_to_prior(prior) for name, prior in json.loads(str(saved["priors"])).items()}
        config = json.loads(str(saved["config"])) if "config" in saved.files else {}
        posterior = Posterior(
            names, np.array([saved["param_" + name] for name in names]).T, saved["log_w"], saved["log_l"], saved["log_z"],
            {key[len("blob_"):]: saved[key] for key in saved.files if key.startswith("blob_")}, priors,
            float(saved["n_like"]), float(saved["n_eff"]), float(saved["wall_time"]), retrieval, path, config)
    # the tuning of this set-up, and a validation of these samples
    tuning = read_tuning(path)
    if tuning is not None and description is not None and tuning["tuned_setup"] == description:
        posterior.tuning = tuning
    if os.path.exists(path + "_validation.npz"):
        validation = load_reweighting(path + "_validation.npz")
        if (validation.names == posterior.names and float(validation.log_z) == posterior.log_z
                and validation.indices.size and validation.indices.min() >= 0
                and validation.indices.max() < len(posterior.theta)
                and np.array_equal(validation.theta, posterior.theta[validation.indices])
                and np.array_equal(validation.log_l, posterior.log_l[validation.indices])):
            posterior.validation = validation
    return posterior
