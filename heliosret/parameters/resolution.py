""" resolves model defaults, retrieval overrides and mutually exclusive physical coordinates """
import numpy as np

from .definitions import ALTERNATIVES
from .surface import check_surface_names, get_surface_name, resolve_surface_values

HEAT_PARAMETERS = ("log_chi", "log_k_f")  # heat engine coordinates replaced by a specified f


def check_alternatives(sampled, overrides, prefix=""):
    """ rejects competing explicit coordinates before either can mask the other """
    chosen = set(sampled).union(overrides)
    check_surface_names(chosen)
    for first, second in ALTERNATIVES:
        if first in chosen and second in chosen:
            raise ValueError(f"cannot specify both {prefix}{first} and {prefix}{second}")
    if "f_factor" in chosen and chosen.intersection(HEAT_PARAMETERS):
        raise ValueError(f"{prefix}f_factor replaces both heat-engine parameters")


def resolve_fixed(defaults, sampled=(), overrides=None, prefix=""):
    """ returns fixed values after replacing the model defaults with explicit choices """
    overrides = overrides or {}
    check_alternatives(sampled, overrides, prefix)
    sampled = {get_surface_name(name) for name in sampled}
    overrides = resolve_surface_values(overrides)
    fixed = dict(resolve_surface_values(defaults))
    chosen = set(sampled).union(overrides)

    # A choice in the retrieval replaces the corresponding model default.
    for first, second in ALTERNATIVES:
        if first in chosen:
            fixed.pop(second, None)
        if second in chosen:
            fixed.pop(first, None)
    if "f_factor" in chosen or "f_factor" in fixed:
        if "f_factor" in fixed and chosen.intersection(HEAT_PARAMETERS):
            raise ValueError(f"{prefix}f_factor replaces both heat-engine parameters")
        for name in HEAT_PARAMETERS:
            fixed.pop(name, None)

    fixed.update(overrides)
    return {name: value for name, value in fixed.items() if name not in sampled}


def calculate_orbit(name, temperature, coordinate):
    """ converts a/R_star and zero-albedo equilibrium temperature [K] using stellar temperature [K] """
    if name == "T_eq0":
        return temperature / np.sqrt(2. * coordinate)
    if name == "a_Rs":
        return 0.5 * (temperature / coordinate) ** 2
    raise KeyError(name)


def get_value(values, name):
    """ returns a fixed parameter or derives the other orbital coordinate """
    name = get_surface_name(name)
    values = resolve_surface_values(values)
    if name in values:
        return values[name]
    if name in ("T_eq0", "a_Rs"):
        other = "a_Rs" if name == "T_eq0" else "T_eq0"
        if other in values:
            return calculate_orbit(name, values["T_eff"], values[other])
    return None
