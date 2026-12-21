""" attaches fixed values and prior distributions to a retrieval """
import numpy as np

from ..inference.priors import convert_to_prior
from .definitions import COMPOSITIONS, list_composition_parameters
from .planetary import DATA_PREFIXES
from .surface import check_cutoff, check_surface_names, get_surface_name


class RetrievalPriors:
    """ configures individual and composition priors, invalidating obsolete engines """

    def _is_known_name(self, name):
        """ checks model parameter names before adding priors or fixed overrides """
        if name.startswith(DATA_PREFIXES):
            return True
        check_surface_names(set(self.priors).union(self.values, [name]), self.prefixes)
        name = get_surface_name(name, self.prefixes)
        if self.companion is not None or name in ("log_Z", "C_O"):
            return name in self.list_parameters()
        return any(name in self.model.list_parameters(composition)
                   for composition in (COMPOSITIONS if self.model.gases else (None,)))

    def get_value(self, name):
        """ returns a fixed override or the corresponding planet's default """
        name = get_surface_name(name, self.prefixes)
        for key, value in self.values.items():
            if get_surface_name(key, self.prefixes) == name:
                return value
        if self.companion is None:
            return self.model.get_value(name)
        for planet in self.list_planets():
            if name in planet.list_parameters():
                return planet.model.get_value(name.removeprefix(planet.prefix))
        return None

    def fix(self, name, value):
        """ fixes a parameter at value: over the model's value, and in place of a prior """
        if not self._is_known_name(name):
            raise ValueError("unknown parameter {}; the parameters: {}".format(name, ", ".join(self.list_parameters())))
        if get_surface_name(name, self.prefixes) in {prefix + "sw_cutoff_um" for prefix in self.prefixes}:
            check_cutoff(value)
        self.values[name] = float(value)
        self.priors.pop(name, None)
        self._refresh_engine()

    def add_prior(self, name, prior):
        """ gives a parameter a prior: a tuple (module docstring) or a frozen scipy.stats distribution """
        if not self._is_known_name(name):
            raise ValueError("unknown parameter {}; the parameters: {}".format(name, ", ".join(self.list_parameters())))
        self.priors[name] = convert_to_prior(prior)
        self.values.pop(name, None)
        self._refresh_engine()

    def add_uniform_prior(self, name, low, high):
        """ gives a parameter a uniform prior between low and high """
        if not low < high:
            raise ValueError("{}: the prior needs low < high".format(name))
        self.add_prior(name, ("uniform", float(low), float(high)))

    def add_gaussian_prior(self, name, sigma, mean=None, low=None, high=None, n_sigma=None):
        """ gives a parameter a Gaussian prior of standard deviation sigma around mean (default: the parameter's
        value), truncated at low and high, or at n_sigma standard deviations from the mean """
        if mean is None:
            mean = self.get_value(name)
            if mean is None:
                raise ValueError("{} has no value to center the prior on: give mean".format(name))
        if n_sigma is not None:
            low = mean - n_sigma * sigma if low is None else low
            high = mean + n_sigma * sigma if high is None else high
        if low is None and high is None:
            self.add_prior(name, ("normal", float(mean), float(sigma)))
        else:
            self.add_prior(name, ("truncnorm", float(mean), float(sigma), -np.inf if low is None else float(low),
                                  np.inf if high is None else float(high)))

    def remove_prior(self, name):
        """ takes the prior of a parameter away: it is fixed again """
        del self.priors[name]
        self._refresh_engine()

    # ------------------------------------------------------------------ composition priors
    def _find_atmosphere(self, planet):
        """ checks the model before constructing gas priors """
        settings = self.find_planet(planet)
        if not settings.model.gases:
            raise ValueError("a bare rock has no composition")
        return settings

    def _set_composition(self, settings, composition_type, priors, fill=None, clr_x_min=None,
                         log_prior_acceptance=0.0):
        """ replaces only the selected planet's composition and its associated priors """
        gases = settings.model.gases
        if settings.composition_type == "equilibrium":
            raise ValueError("use equilibrium.free_gases for independent VMRs or copy the model with equilibrium=None")

        # A subset of a VMR or partial-pressure prior can be changed in place.
        if (composition_type in ("vmr", "partial_pressures") and settings.composition_type == composition_type
                and settings.fill == fill):
            for name, prior in priors.items():
                key = settings.make_name(name)
                self.priors[key] = prior
                self.values.pop(key, None)
            self._refresh_engine()
            return

        # Partial pressures determine the surface pressure. Other coordinates retain its prior.
        for name in list_composition_parameters(gases, settings.composition_type, settings.fill):
            if name != "log_p_surf" or composition_type == "partial_pressures":
                self.priors.pop(settings.make_name(name), None)
                self.values.pop(settings.make_name(name), None)
        composition = dict(type=composition_type, fill=fill, clr_x_min=clr_x_min,
                           log_prior_acceptance=log_prior_acceptance)
        self.system.compositions[self.prefixes.index(settings.prefix)] = composition
        self.priors.update({settings.make_name(name): prior for name, prior in priors.items()})
        self._drop_engine()

    def add_dirichlet_prior(self, alpha=None, *, planet=None):
        """ gives the selected planet a symmetric Dirichlet mixing ratio prior and a separate surface pressure """
        from .composition import make_dirichlet_priors
        settings = self._find_atmosphere(planet)
        self._set_composition(settings, "dirichlet", make_dirichlet_priors(settings.model.gases, alpha))

    def add_clr_prior(self, variant="piette", filler=None, x_min=None, *, planet=None):
        """ gives the centered log-ratios clr_<gas> of the mixing ratios the prior of Piette et al. (2022; "piette"),
        Benneke & Seager (2012; "benneke_seager": uniform where every mixing ratio is >= x_min, default 1e-12; the
        evidence is that of this accepted part of the prior box) or Damiano & Hu (2021; "damiano"). filler: the gas
        whose log-ratio follows from the others (default the last); log_p_surf needs its own prior or value """
        from .composition import make_clr_priors, calculate_clr_log_acceptance, CLR_X_MIN
        settings = self._find_atmosphere(planet)
        gases = settings.model.gases
        x_min = CLR_X_MIN if x_min is None else x_min
        acceptance = (calculate_clr_log_acceptance(len(gases), x_min) if variant == "benneke_seager"
                      else 0.0)
        self._set_composition(settings, "clr", make_clr_priors(gases, variant, x_min, filler),
                              clr_x_min=0.0 if variant == "damiano" else x_min, log_prior_acceptance=acceptance)

    def add_partial_pressure_priors(self, low_bar, high_bar, gases=None, *, planet=None):
        """ gives selected gases log-uniform partial pressures [bar] on one planet """
        settings = self._find_atmosphere(planet)
        priors = {"log_p_" + gas: ("uniform", float(np.log10(low_bar)), float(np.log10(high_bar)))
                  for gas in settings.check_gases(gases)}
        self._set_composition(settings, "partial_pressures", priors)

    def add_mixing_ratio_priors(self, low, high, fill, gases=None, *, planet=None):
        """ gives selected gases log-uniform volume mixing ratios and assigns the remainder to fill """
        from .composition import fill_fractions
        settings = self._find_atmosphere(planet)
        background = fill_fractions(settings.model.gases, fill)
        priors = {"log_x_" + gas: ("uniform", float(np.log10(low)), float(np.log10(high)))
                  for gas in settings.check_gases(gases) if gas not in background}
        self._set_composition(settings, "vmr", priors, fill=fill)

    def add_coverage_prior(self, *, planet=None):
        """ gives the selected planet's limb sectors a flat Dirichlet prior """
        from .composition import make_coverage_priors
        settings = self._find_atmosphere(planet)
        for name, prior in make_coverage_priors().items():
            self.add_prior(settings.make_name(name), prior)
