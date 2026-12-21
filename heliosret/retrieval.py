""" Retrievals. Retrieval: a model (heliosret.models), data and priors, sampled with nautilus into a Posterior.
PosteriorSampler: the engine under it (priors, the Gaussian likelihood of a forward engine, the nautilus run and its
saving). Priors: ("uniform", lo, hi), ("normal", mu, sd), ("truncnorm", mu, sd, lo, hi), ("beta", a, b), ("histogram",
counts, bin edges), ("scipy", name, args, keywords) for a scipy.stats distribution. """
import numpy as np

from .inference.priors import convert_to_prior, format_prior, make_distribution
from .inference.sampler import BATCH_PER_PROCESS, PosteriorSampler
from .inference.workers import HeliosPool, _set_up_worker, _calculate_worker_loglike
from .io.archive import claim_checkpoints, convert_to_json
from .io.legacy import LEGACY_DEPTH, LegacyTransit
from .data import Dataset, MultiplanetTransit, JointTransit
from .diagnostics import quantities
from .inference import execution, draws
from .inference.execution import N_LIVE
from .inference.draws import PRIOR_CHUNK
from .diagnostics.quantities import MIN_MIXING_RATIO
from .engines.multiplanet import make_multiplanet_forward
from .parameters.planetary import PlanetSystem
from .parameters.priors import RetrievalPriors
from .parameters import describe_parameter
from .parameters.surface import get_surface_name

# Older callers also import parameter helpers from this module.
from .parameters import ALTERNATIVES, COMPOSITIONS, list_composition_parameters
from .parameters.planetary import DATA_PREFIXES, DEFAULT_NAMES, PlanetParameters, make_prefixes, split_parameters

NONCONVERGED = 1e-3             # dayside runs that stop above the criterion count up to this final residual


class Retrieval(RetrievalPriors):
    """ a model, data and priors. Every parameter keeps the model's value unless it gets a prior here; run() samples
    the posterior with nautilus and returns a Posterior """

    def __init__(self, model=None, data=None, nonconverged=NONCONVERGED, companion=None, planet_names=None,
                 *, models=None, eclipse_planet=None):
        """ model: an Atmosphere or a BareRock (heliosret.models); data: a Dataset or several, eclipse and transit
        (add_data adds more). MultiplanetTransit requires a second model, companion.
        For example, planet_names=("inner", "outer") uses inner_Rp_Rs and outer_Rp_Rs instead of
        Rp_Rs and c_Rp_Rs. Either planet can be an Atmosphere or a BareRock. Alternatively,
        models={"inner": planet_a, "outer": planet_b} specifies both models in transit order.
        eclipse_planet selects the planet with eclipse data (default first).
        nonconverged: dayside runs that miss the radiative criterion get ln L = -inf ("reject"),
        are used ("accept"), or are used up to this final residual """
        self.system = PlanetSystem(model, companion, planet_names, models, eclipse_planet)
        self.nonconverged = nonconverged
        self.datasets, self.priors, self.values = [], {}, {}
        self._planet_forwards = {}
        self._forward = self._sampler = None
        for dataset in ([data] if isinstance(data, Dataset) else data or []):
            self.add_data(dataset)

    @property
    def models(self):
        """ the named planet models in transit order """
        return self.system.named_models

    @property
    def planet_names(self):
        return self.system.planet_names

    @property
    def prefixes(self):
        return self.system.prefixes

    @property
    def model(self):
        return self.system.models[0]

    @property
    def companion(self):
        return self.system.models[1] if len(self.system.models) > 1 else None

    @property
    def composition(self):
        return self.system.compositions[0]

    @composition.setter
    def composition(self, value):
        self.system.compositions[0] = value

    @property
    def companion_composition(self):
        return self.system.compositions[1]

    @companion_composition.setter
    def companion_composition(self, value):
        self.system.compositions[1] = value

    # ------------------------------------------------------------------ data
    def add_data(self, dataset):
        """ adds a Dataset (heliosret.data): eclipse or transit depths in bands """
        if not isinstance(dataset, Dataset):
            raise TypeError("data are Datasets (Dataset.from_file, from_bins, from_photometry)")
        # Earlier scripts explicitly requested the legacy depth coordinate via JointTransit.
        if isinstance(dataset, JointTransit) and self.companion is None:
            self.system.models.append(LegacyTransit())
        self.datasets.append(dataset)
        self._drop_engine()

    def _concatenate_data(self, kind):
        """ returns the Datasets of a kind as one, or None """
        datasets = [dataset for dataset in self.datasets if dataset.kind == kind]
        if len(datasets) < 2:
            return datasets[0] if datasets else None
        return Dataset.concatenate(*datasets)

    @property
    def eclipse(self):
        return self._concatenate_data("eclipse")

    @property
    def transit(self):
        return self._concatenate_data("transit")

    # ------------------------------------------------------------------ parameters
    @property
    def composition_type(self):
        return self.model.composition if self.composition is None else self.composition["type"]

    @property
    def fill(self):
        return self.model.fill if self.composition is None else self.composition["fill"]

    def list_parameters(self):
        """ returns the names of the parameters of this set-up: the model's with this composition, then per kind of
        data jitter_<kind>, and per data group offset_<group> and jitter_<group> """
        names = [name for planet in self.list_planets() for name in planet.list_parameters()]
        for kind in ("eclipse", "transit"):
            dataset = self._concatenate_data(kind)
            if dataset is not None:
                names.extend(dataset.noise.offsets)
                names.extend(dataset.noise.jitters)
        return list(dict.fromkeys(names))

    def list_planets(self):
        """ returns the planet settings in the order of the transit depth vector """
        return self.system.list_planets(self.priors, self.values)

    def find_planet_index(self, planet):
        """ finds a planet's position in the transit vector by name """
        return self.system.find_index(planet)

    def find_planet(self, planet=None):
        """ finds a planet by its configured name, defaulting to the primary """
        return self.list_planets()[self.find_planet_index(planet)]

    # ------------------------------------------------------------------ checks and the set-up in words
    def find_missing_parameters(self):
        """ returns the parameters that need a prior or a value and have neither """
        return [name for planet in self.list_planets() for name in planet.find_missing_parameters()]

    def check(self):
        """ raises a ValueError that lists what the set-up lacks: data, priors, parameters without a prior or value,
        names that are not parameters of it, both parameters of an alternative pair sampled """
        problems = []
        if isinstance(self.transit, MultiplanetTransit) and self.companion is None:
            problems.append("MultiplanetTransit requires companion=Atmosphere(...) or companion=BareRock(...)")
        if self.companion is not None and not isinstance(self.transit, MultiplanetTransit):
            problems.append("a companion model needs MultiplanetTransit data")
        if not self.datasets:
            problems.append("no data: add_data(Dataset)")
        if not self.priors:
            problems.append("no priors: nothing to sample")
        valid = self.list_parameters()
        unknown = [name for name in list(self.priors) + list(self.values)
                   if get_surface_name(name, self.prefixes) not in valid]
        if unknown:
            problems.append("not parameters of this set-up: {} (its parameters: {})".format(
                ", ".join(unknown), ", ".join(valid)))
        if getattr(self.system.models[self.system.eclipse_index], "transit_only", False) and self.eclipse is not None:
            problems.append("a transit-only BareRock cannot predict an eclipse")
        missing = self.find_missing_parameters()
        if missing:
            problems.append("no prior or value for: {}".format(", ".join(missing)))
        if problems:
            raise ValueError("the retrieval is not set up:\n  " + "\n  ".join(problems))

    def get_summary(self):
        """ returns the set-up in words: the model, the data, and every parameter with its prior or fixed value """
        lines = []
        planets = self.list_planets()
        labels = self.planet_names or ("model", "companion")
        for label, planet in zip(labels, planets):
            model = planet.model
            line = f"{label}: {type(model).__name__}"
            if model.gases:
                line += f" of {', '.join(model.gases)}, composition {planet.composition_type}"
                if planet.fill:
                    line += f" (fill {planet.fill})"
            lines.append(line)
        for dataset in self.datasets:
            groups = sorted(set(dataset.groups) - {""})
            lines.append("data: {} ({}, {} band{}{})".format(
                dataset.name, dataset.kind, len(dataset), "" if len(dataset) == 1 else "s",
                "" if not groups else "; groups " + ", ".join(groups)))
        fixed = {}
        for planet in planets:
            fixed.update({planet.make_name(name): value for name, value in planet.fixed.items()})
        fixed.update(self.values)
        valid = self.list_parameters()
        rows = [(name, format_prior(prior)) for name, prior in self.priors.items()]
        rows += [(name, "fixed at {:.6g}".format(fixed[name])) for name in valid if name in fixed]
        width = max([len(row[0]) for row in rows] + [9])
        prior_width = max([len(row[1]) for row in rows] + [14])
        lines.append("{:<{}}  {:<{}}  {}".format("parameter", width, "prior or value", prior_width, "meaning"))
        prefixes = self.prefixes if self.companion is not None else ()
        lines += ["{:<{}}  {:<{}}  {}".format(name, width, text, prior_width, describe_parameter(name, prefixes))
                  for name, text in rows]
        return "\n".join(lines)

    def __repr__(self):
        return self.get_summary()

    # ------------------------------------------------------------------ derived quantities and the prior
    def _calculate_mixing_ratios(self, parameters, planet=None):
        """ returns mixing ratios, surface pressures [bar] and the accepted draws for one planet """
        return quantities.calculate_mixing_ratios(self, parameters, planet)

    def calculate_quantities(self, parameters):
        """ derives partial pressures [bar], mixing ratios and mean molar masses [g/mol] by planet """
        return quantities.calculate_quantities(self, parameters)

    def draw_prior(self, n_draws, seed=None):
        """ returns n_draws draws of the prior as calculate_quantities gives them: the sampled parameters and the
        derived quantities. Where a composition prior rejects part of its box, only accepted draws """
        return draws.draw_prior(self, n_draws, seed)

    # ------------------------------------------------------------------ the engine
    def _refresh_engine(self):
        """ gives the engine its fixed parameters again, after a change of the priors or the fixed values """
        if self.companion is not None:
            self._drop_engine()
        if self._forward is not None:
            self._forward.fixed = self.model.make_fixed(self.priors, self.values)
        self._sampler = None

    def _drop_engine(self):
        """ closes the engine of a set-up whose data or composition changed """
        from .engines.resources import close_forward
        if self._forward is not None:
            close_forward(self._forward)
        for engine in self._planet_forwards.values():
            close_forward(engine)
        self._planet_forwards.clear()
        self._forward = self._sampler = None

    def get_planet_forward(self, index):
        """ allocates only the requested planet when drawing predictions or calculating albedo """
        if self.companion is None:
            return self.forward
        if self._forward is not None:
            return self._forward.engines[index]
        if index not in self._planet_forwards:
            data = self.transit
            if not isinstance(data, MultiplanetTransit):
                raise ValueError("a companion model needs MultiplanetTransit data")
            settings = self.list_planets()[index]
            eclipse = self.eclipse if index == self.system.eclipse_index else None
            # Offer the other planet's opacity cache only within this serial retrieval.
            other = next(iter(self._planet_forwards.values()), None)
            backend = getattr(other, "_backend", None)
            self._planet_forwards[index] = settings.make_forward(eclipse, data.datasets[index],
                                                                  transmission_backend=backend)
        return self._planet_forwards[index]

    @property
    def forward(self):
        """ the forward engine of this set-up (heliosret.forward), built at its first use """
        if self._forward is None:
            transit = self.transit
            if isinstance(transit, MultiplanetTransit):
                try:
                    self._forward = make_multiplanet_forward(self, transit)
                except BaseException:
                    self._drop_engine()
                    raise
                # Ownership of both engines passes to the combined forward model.
                self._planet_forwards.clear()
            elif self.companion is not None:
                raise ValueError("a companion model needs MultiplanetTransit data")
            else:
                self._forward = self.find_planet().make_forward(self.eclipse, transit)
        return self._forward

    @property
    def log_prior_acceptance(self):
        return sum((planet.composition or {}).get("log_prior_acceptance", 0.) for planet in self.list_planets())

    @property
    def sampler(self):
        """ the PosteriorSampler of this set-up, built at its first use """
        if self._sampler is None:
            self._sampler = PosteriorSampler(self.priors, self.forward, nonconverged=self.nonconverged,
                                             log_prior_acceptance=self.log_prior_acceptance,
                                             planet_names=self.planet_names)
        return self._sampler

    def calculate_model(self, theta, *, planet=None):
        """ returns a prediction with spectra, or None for an invalid physical point """
        if planet is None:
            return self.forward(theta, keep=True)
        index = self.find_planet_index(planet)
        local = self.system.routes.split(theta)[index]
        return self.get_planet_forward(index)(local, keep=True)

    def calculate_loglike_terms(self, theta):
        """ returns the individual log likelihoods or a rejection at an invalid model point """
        from .inference.likelihood import accepts_climate, calculate_observation_terms
        prediction = self.forward(theta)
        if not accepts_climate(prediction, self.nonconverged):
            return {"climate": -np.inf}
        return calculate_observation_terms({**self.forward.fixed, **theta}, prediction, self.forward)

    def calculate_loglike(self, theta):
        """ returns ln L of the parameters theta """
        return float(self.sampler.calculate_loglike(theta)[0])

    def calculate_bond_albedo(self, theta, model=None, *, planet=None):
        """ returns one planet's Bond albedo using its dayside, or None for rejected samples """
        index = self.find_planet_index(planet)
        body = self.system.models[index]
        if getattr(body, "transit_only", False):
            raise ValueError("a transit-only bare rock has no albedo model")
        engine = self.get_planet_forward(index)
        local = self.system.routes.split(theta)[index] if self.companion is not None else theta
        if not body.gases:
            return engine.calculate_bond_albedo(local)
        if model is None:
            model = engine(local, keep=True)
        elif hasattr(model, "planets"):
            model = model.planets[self.system.names[index]]
        if model is None:
            return None
        if getattr(model, "result", None) is None:
            raise ValueError("Bond albedo requires a dayside column")
        return engine.calculate_bond_albedo(model.result)

    def find_prior_medians(self):
        """ returns {name: median of its prior} """
        medians = {}
        for name, prior in self.priors.items():
            distribution = make_distribution(prior)
            medians[name] = float(0.5 * (distribution[0] + distribution[1]) if isinstance(distribution, tuple)
                                  else distribution.ppf(0.5))
        return medians

    def make_reference(self, **changes):
        """ returns the copy on the reference model (Atmosphere.make_reference: HELIOS's standard settings and the
        eclipse from an opacity-sampling pass; changes: other arguments of it), where runs that stop above the
        criterion count up to models.REFERENCE_NONCONVERGED. A tabulated bare rock uses direct quadrature.
        A direct bare rock has no reference """
        from .models import REFERENCE_NONCONVERGED
        references = [body.make_reference(**changes) if body.gases else body.make_reference()
                      for body in self.system.models]
        if all(reference is None for reference in references):
            return None
        reference = self.copy(nonconverged=REFERENCE_NONCONVERGED)
        reference.system.models = [new or old for new, old in zip(references, self.system.models)]
        return reference

    def tune(self, path, resume=True, verbose=True, **options):
        """ chooses the vertical grid and radiative criterion of the dayside runs before a retrieval, and puts this
        retrieval on the model with them (heliosret.tuning): the candidate margin places after the cheapest with
        which the finished retrieval would reweight to the reference model at ESS / N >= target, forecast from a
        pilot run. Returns
        the tuning (a dict: the candidates tested and the chosen one; tuning.format_tuning gives its table), None
        for a bare rock. Writes <path>_pilot* and <path>_tuning.json; the same set-up tuned again at this path gets
        the saved choice (resume=False: tuned anew).
        options: target=0.99; margin=1 (0: the cheapest candidate at the target itself);
        candidates=[dict(layers_per_decade=, min_layers=, criterion=), ...], cheapest first
        (default tuning.CANDIDATES; the model's own settings are always the last); n_draws=100 draws of the pilot's
        posterior; n_live=200 and n_eff=500 of the pilot's nautilus run, and others of it (e.g. n_like_max); seed;
        n_processes """
        return execution.tune(self, path, resume, verbose, **options)

    def run(self, path, n_live=N_LIVE, seed=None, n_processes=1, resume=True, verbose=True, config=None, tune=False,
            validate=False, **run_options):
        """ samples the posterior with nautilus and returns the Posterior. Writes <path>.h5 (nautilus checkpoints: an
        interrupted run continues from them when run again; resume=False starts over), <path>_setup.json (the
        set-up the checkpoints belong to) and <path>_posterior.npz (load_posterior reads it). n_processes: more than
        one starts that many processes, each with its own engine (for several GPUs; the script then needs the
        `if __name__ == "__main__":` guard); config: a dict of notes saved with the posterior (Posterior.config);
        run_options: of nautilus's Sampler.run, e.g. n_eff, f_live, n_like_max.
        tune: before sampling, choose the vertical grid and radiative criterion (True, or a dict of the options of
        tune()); the retrieval is then on the tuned model. validate: after sampling, reweight draws of the posterior
        to the reference model (True, a number of draws, or a dict of the options of Posterior.validate) """
        return execution.run(
            self, path, n_live, seed, n_processes, resume, verbose, config, tune, validate, **run_options)

    def _claim_checkpoints(self, path, description, resume):
        claim_checkpoints(path, description, resume)

    def _try_forward(self, verbose):
        """ runs the forward model once, at the prior medians: a set-up error ends the run here; a model that fails
        there for another reason is only reported. The call leaves the warm starts as they were, so the run that
        follows does not depend on it """
        return execution.try_forward(self, verbose)

    # ------------------------------------------------------------------ copies and descriptions
    def get_description(self):
        """ returns the set-up as a dict of numbers, strings and lists (make_retrieval reads it) """
        # Complete run descriptions already identify legacy fits by their depth prior or value.
        data = [dataset.get_description() for dataset in self.datasets]
        for description in data:
            description.pop("legacy_depth", None)
        return dict(model=self.model.get_description(), data=data,
                    priors={name: list(prior) for name, prior in self.priors.items()}, values=dict(self.values),
                    composition=self.composition, nonconverged=self.nonconverged,
                    **({} if not self.system.eclipse_index else {"eclipse_planet": self.system.names[self.system.eclipse_index]}),
                    **({} if self.planet_names is None else {"planet_names": list(self.planet_names)}),
                    **({} if self.companion_composition is None else {"companion_composition": self.companion_composition}),
                    **({} if self.companion is None or isinstance(self.companion, LegacyTransit)
                       else {"companion": self.companion.get_description()}))

    def copy(self, model=None, nonconverged=None, data=None):
        """ returns a copy with the same data, priors and fixed values, on another model and with another treatment
        of non-converged runs if given (e.g. model.copy(criterion=1e-8) and 1e-6 for a reference run). data: other
        Datasets, e.g. those of kind "eclipse" alone for the dayside of a joint fit; the priors stay as they are """
        copy = Retrieval(self.model if model is None else model, list(self.datasets if data is None else data),
                         self.nonconverged if nonconverged is None else nonconverged, companion=self.companion,
                         planet_names=self.planet_names)
        copy.system.eclipse_index = self.system.eclipse_index
        copy.priors, copy.values = dict(self.priors), dict(self.values)
        copy.composition = None if self.composition is None else dict(self.composition)
        if self.companion_composition is not None:
            copy.companion_composition = dict(self.companion_composition)
        return copy

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """ frees the GPU memory of the engine """
        self._drop_engine()


def make_retrieval(description):
    """ returns the Retrieval of a description (Retrieval.get_description) """
    from .models import make_model
    companion = make_model(description["companion"]) if "companion" in description else None
    if companion is None and (LEGACY_DEPTH in description["priors"] or LEGACY_DEPTH in description["values"]):
        companion = LegacyTransit()
    retrieval = Retrieval(make_model(description["model"]),
                          [Dataset.from_description(dataset) for dataset in description["data"]],
                          description["nonconverged"],
                          companion=companion, planet_names=description.get("planet_names"),
                          eclipse_planet=description.get("eclipse_planet"))
    retrieval.priors = {name: convert_to_prior(prior) for name, prior in description["priors"].items()}
    retrieval.values = dict(description["values"])
    retrieval.composition = description["composition"]
    retrieval.companion_composition = description.get("companion_composition")
    return retrieval


def make_sampler(description):
    """ returns the PosteriorSampler of a Retrieval description (the builder of HeliosPool workers) """
    return make_retrieval(description).sampler
