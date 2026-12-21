""" maps sampled and fixed parameters to each planet's own model """
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .resolution import check_alternatives
from ..io.legacy import LEGACY_DEPTH, LegacyTransit

DEFAULT_NAMES = ("b", "c")            # planet selectors for earlier retrievals
DEFAULT_PREFIXES = ("", "c_")         # parameter prefixes for earlier retrievals
DATA_PREFIXES = ("jitter_", "offset_")  # shared observational parameter names


def make_prefixes(planet_names):
    """ returns two unambiguous prefixes, preserving the original names if omitted """
    if planet_names is None:
        return DEFAULT_PREFIXES
    if (not isinstance(planet_names, (list, tuple)) or len(planet_names) != len(DEFAULT_PREFIXES)
            or not all(isinstance(name, str) and name.isidentifier() for name in planet_names)):
        raise ValueError("planet_names must contain two nonempty identifiers")
    prefixes = tuple(name + "_" for name in planet_names)
    if (prefixes[0].startswith(prefixes[1]) or prefixes[1].startswith(prefixes[0])
            or any(prefix.startswith(DATA_PREFIXES) for prefix in prefixes)):
        raise ValueError("planet prefixes must be distinct and cannot overlap each other, offset_ or jitter_")
    return prefixes


class ParameterMap:
    """ caches the planet and local name for each sampled parameter """

    def __init__(self, prefixes):
        self.prefixes = prefixes
        self.routes = {}

    def find_route(self, name):
        """ returns the planet index and unprefixed name, or None for a data parameter """
        if name.startswith(DATA_PREFIXES):
            return None
        if name == LEGACY_DEPTH and self.prefixes == DEFAULT_PREFIXES:
            return 1, "depth_ppm"
        # Check nonempty prefixes before the unprefixed primary of older fits.
        for index in reversed(range(len(self.prefixes))):
            prefix = self.prefixes[index]
            if name.startswith(prefix):
                return index, name.removeprefix(prefix)
        raise ValueError(f"parameter {name} needs a planet prefix from {self.prefixes}")

    def split(self, theta):
        """ separates the planet parameters in data order """
        parameters = tuple({} for _ in self.prefixes)
        for name, value in theta.items():
            if name not in self.routes:
                self.routes[name] = self.find_route(name)
            route = self.routes[name]
            if route is not None:
                index, local = route
                parameters[index][local] = value
        return parameters


def split_parameters(values, prefixes):
    """ separates the planet parameters for older callers """
    return ParameterMap(prefixes).split(values)


class PlanetSystem:
    """ keeps models and their composition settings in observed transit order """

    def __init__(self, model, companion, planet_names, models, eclipse_planet):
        if models is not None:
            if any(value is not None for value in (model, companion, planet_names)):
                raise ValueError("models supplies both the models and their planet names")
            if not isinstance(models, Mapping) or len(models) != len(DEFAULT_NAMES):
                raise ValueError("models requires two named planets in the order of the transit spectra")
            planet_names = tuple(models)
            model, companion = models.values()
            if companion is None:
                raise TypeError("missing companion model")
        if planet_names is not None and companion is None:
            raise ValueError("planet_names requires a companion model")
        self.planet_names = None if planet_names is None else tuple(planet_names)
        self.prefixes = make_prefixes(planet_names)
        self.names = self.planet_names or DEFAULT_NAMES
        self.models = [model] if companion is None else [model, companion]
        if not all(callable(getattr(planet, "make_forward", None)) for planet in self.models):
            raise TypeError("each model must be an Atmosphere or a BareRock")
        self.compositions = [None] * len(self.names)
        self.routes = ParameterMap(self.prefixes)
        self.eclipse_index = self.find_index(eclipse_planet)

    def find_index(self, planet):
        """ returns the position of a named planet, defaulting to the first """
        if planet is None:
            return 0
        if len(self.models) == 1 or planet not in self.names:
            raise ValueError(f"unknown planet {planet!r}")
        return self.names.index(planet)

    @property
    def named_models(self):
        return MappingProxyType(dict(zip(self.names, self.models)))

    def list_planets(self, priors, values):
        """ resolves model parameters and composition choices for each planet """
        if len(self.models) == 1:
            return [PlanetParameters(self.models[0], "", priors, values, self.compositions[0])]
        return [PlanetParameters(*settings) for settings in zip(
            self.models, self.prefixes, self.routes.split(priors), self.routes.split(values),
            self.compositions, strict=True)]


@dataclass
class PlanetParameters:
    """ groups the local parameters and composition used to build one planet's engine """
    model: object
    prefix: str
    priors: dict
    values: dict
    composition: dict | None

    @property
    def composition_type(self):
        return self.model.composition if self.composition is None else self.composition["type"]

    @property
    def fill(self):
        return self.model.fill if self.composition is None else self.composition["fill"]

    @property
    def fixed(self):
        check_alternatives(self.priors, self.values, self.prefix)
        return self.model.make_fixed(self.priors, self.values)

    def make_name(self, name):
        """ returns the parameter name used by the sampler """
        if name == "depth_ppm" and isinstance(self.model, LegacyTransit):
            return LEGACY_DEPTH
        return self.prefix + name

    def list_parameters(self):
        return [self.make_name(name) for name in self.model.list_parameters(self.composition_type, self.fill)]

    def find_missing_parameters(self):
        given = set(self.priors) | set(self.fixed)
        missing = self.model.find_missing_parameters(given, self.composition_type, self.fill)
        return [self.make_name(name) for name in missing]

    def make_forward(self, eclipse, transit, *, transmission_backend=None):
        """ builds the planet's engine without any parameters of the other planet """
        from ..models import Atmosphere
        backend = {}
        if type(self.model) is Atmosphere and self.model.forward_class is None and transmission_backend is not None:
            backend["transmission_backend"] = transmission_backend
        return self.model.make_forward(eclipse=eclipse, transit=transit, composition=self.composition_type,
                                       fill=self.fill, clr_x_min=(self.composition or {}).get("clr_x_min"),
                                       fixed=self.fixed, **backend)

    @property
    def has_uniform_composition(self):
        return bool(self.model.gases) and self.composition_type != "equilibrium"

    def check_gases(self, gases):
        """ checks that the requested gases belong to this planet """
        selected = self.model.gases if gases is None else list(gases)
        unknown = [gas for gas in selected if gas not in self.model.gases]
        if unknown or not self.model.gases:
            raise ValueError(f"{unknown or 'gases'} not among the model's gases {self.model.gases}")
        return selected
