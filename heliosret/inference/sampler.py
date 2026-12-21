"""Nautilus adapter for PHAETHON priors, likelihoods and diagnostic blobs."""
import time
import numpy as np

from ..engines.bare_rock import BareRockForward
from ..engines.errors import NUMERICAL_ERRORS
from ..io.archive import save_samples
from .likelihood import accepts_climate, calculate_observation_terms, data_loglike
from .priors import make_distribution


MAX_BATCH = 64                  # bound temporary ring and wavelength arrays per CPU batch
BATCH_PER_PROCESS = 16          # nautilus batch size per pool process (n_batch default with a pool)
PLANET_OUTPUTS = ("T_surface", "f", "T_scale")  # temperature [K], redistribution and temperature scale


class PosteriorSampler:
    """ parameters: {name: prior}. nonconverged: HELIOS runs that missed the radiative criterion get ln L = -inf
    ('reject'), are used ('accept'), or are used if the final Newton residual is below this number. forward may be None
    in the main process of a HeliosPool run (give n_eclipse, n_transit then). log_prior_acceptance: ln of the fraction
    of the prior box where the model is defined (e.g. forward.calculate_clr_log_acceptance for Benneke & Seager's CLR
    prior); save() gives ln Z of the prior restricted to it """

    def __init__(self, parameters, forward=None, nonconverged="reject", n_eclipse=None, n_transit=None,
                 log_prior_acceptance=0.0, planet_names=None):
        if not (nonconverged in ("reject", "accept") or isinstance(nonconverged, (int, float))):
            raise ValueError("nonconverged must be 'reject', 'accept' or a residual threshold")
        self.parameters = dict(parameters)
        self.forward, self.nonconverged = forward, nonconverged
        # Unnamed fits keep the original scalar fields and checkpoint layout.
        self.planet_names = planet_names
        self.log_prior_acceptance = float(log_prior_acceptance)
        has_eclipse = forward is not None and forward.eclipse is not None
        has_transit = forward is not None and forward.transit is not None
        self.n_eclipse = len(forward.eclipse) if has_eclipse else (n_eclipse or 0)
        self.n_transit = len(forward.transit) if has_transit else (n_transit or 0)
        self.failures = []

    def make_prior(self):
        """ returns the nautilus Prior of the parameters """
        import nautilus
        prior = nautilus.Prior()
        for name, parameter_prior in self.parameters.items():
            prior.add_parameter(name, dist=make_distribution(parameter_prior))
        return prior

    @property
    def blobs_dtype(self):
        prefixes = [name + "_" for name in self.planet_names] if self.planet_names else [""]
        dtype = [(prefix + field, float) for prefix in prefixes for field in PLANET_OUTPUTS]
        dtype.extend([("converged", bool), ("residual", float), ("runtime", float)])
        if self.n_eclipse:
            dtype.append(("eclipse", float, (self.n_eclipse,)))
        if self.n_transit:
            dtype.append(("transit", float, (self.n_transit,)))
        return dtype

    def _make_blobs(self, model=None):
        """ returns the blobs of a forward Model (all NaN without one) """
        nan = np.nan
        # The spectra use one covariance likelihood. Each planet keeps its own thermal diagnostics.
        if self.planet_names:
            planets = [model.planets[name] if model is not None else None for name in self.planet_names]
        else:
            planets = (model,)
        blobs = []
        for planet in planets:
            for field in PLANET_OUTPUTS:
                value = getattr(planet, field, None)
                blobs.append(nan if value is None else value)
        blobs.extend([False, nan, nan] if model is None else [
            bool(model.converged), nan if model.residual is None else model.residual, model.runtime])
        if self.n_eclipse:
            blobs.append(np.full(self.n_eclipse, nan) if model is None or model.eclipse is None else model.eclipse)
        if self.n_transit:
            blobs.append(np.full(self.n_transit, nan) if model is None or model.transit is None else model.transit)
        return tuple(blobs)

    def calculate_loglike(self, theta):
        """ returns (ln L, blobs) of the parameters theta """
        try:
            model = self.forward(theta)
        except NUMERICAL_ERRORS as error:
            self.failures.append((dict(theta), repr(error)[:300]))
            return (-np.inf,) + self._make_blobs()
        if not accepts_climate(model, self.nonconverged):
            return (-np.inf,) + self._make_blobs(model)
        loglike = data_loglike(self.forward, model, theta)
        return (loglike if np.isfinite(loglike) else -np.inf,) + self._make_blobs(model)

    def _calculate_batch(self, theta):
        """ evaluates one block, preserving the scalar rejection and direct-integration rules """
        count = len(next(iter(theta.values())))
        try:
            model = self.forward.calculate_batch(theta)
        except NUMERICAL_ERRORS:
            model = None
        if model is None:
            # The standard path records numerical failures for individual points.
            rows = [self.calculate_loglike({name: column[i] for name, column in theta.items()})
                    for i in range(count)]
            return tuple(np.asarray(column) for column in zip(*rows))

        # Keep exactly the field order and types used by existing checkpoints.
        terms = calculate_observation_terms({**self.forward.fixed, **theta}, model, self.forward)
        loglike = sum(terms.values())
        blobs = [model.T_surface, model.f, np.full(count, np.nan), np.ones(count, bool),
                 np.full(count, np.nan), model.runtime]
        if self.n_eclipse:
            blobs.append(model.eclipse)
        if self.n_transit:
            blobs.append(model.transit)
        return (np.where(np.isfinite(loglike), loglike, -np.inf), *blobs)

    def calculate_loglike_batch(self, theta):
        """ returns log likelihoods and diagnostic columns for a batch of bare surfaces """
        count = len(next(iter(theta.values())))
        if count == 0 or any(np.shape(column) != (count,) for column in theta.values()):
            raise ValueError("expected nonempty parameter columns of equal length")
        if type(self.forward) is not BareRockForward:
            raise ValueError("batch evaluation requires a single bare surface")

        # Split large requests without changing the sample order.
        blocks = []
        for start in range(0, count, MAX_BATCH):
            block = {name: column[start:start + MAX_BATCH] for name, column in theta.items()}
            blocks.append(self._calculate_batch(block))
        return tuple(np.concatenate(column) for column in zip(*blocks))

    def sample(self, filepath, n_live=1000, pool=None, n_batch=None, seed=None, resume=True, verbose=True,
               **run_kwargs):
        """ returns the nautilus Sampler after its run (checkpoints in filepath, .h5); run_kwargs: e.g. f_live, n_eff,
        n_like_max, timeout """
        import nautilus
        if pool is not None and n_batch is None:
            n_batch = BATCH_PER_PROCESS * pool._processes
        # nautilus trains its networks on the last pool given; a HeliosPool maps the likelihood only, so it gets none
        batched = pool is None and type(self.forward) is BareRockForward and self.forward.supports_batch
        calculate_loglike = self.calculate_loglike_batch if batched else self.calculate_loglike
        sampler = nautilus.Sampler(self.make_prior(), calculate_loglike, n_live=n_live, pass_dict=True,
                                   vectorized=batched,
                                   pool=None if pool is None else (pool, None), n_batch=n_batch, seed=seed,
                                   filepath=filepath, resume=resume, blobs_dtype=self.blobs_dtype)
        t_start = time.time()
        sampler.run(verbose=verbose, discard_exploration=True, **run_kwargs)
        sampler.wall_time = time.time() - t_start
        return sampler

    def save(self, sampler, path, config=None, description=None):
        """ writes the posterior (points, log weights, ln L, blobs), the evidence (the sampler's ln Z -
        log_prior_acceptance), the configuration and the description of the Retrieval to path (.npz) """
        save_samples(self.parameters, self.log_prior_acceptance, sampler, path, config, description)
