""" resolves surface parameters without renaming the columns of earlier fits """
import numpy as np


SURFACE_ALIASES = {"A_s": "A_sw", "albedo_cutoff_um": "sw_cutoff_um"}


def get_surface_name(name, prefixes=("",)):
    """ returns the current parameter name, preserving a planet prefix """
    for prefix in prefixes:
        if name.startswith(prefix):
            local = name.removeprefix(prefix)
            if local in SURFACE_ALIASES:
                return prefix + SURFACE_ALIASES[local]
    return name


def check_surface_names(names, prefixes=("",)):
    """ rejects two spellings of the same physical coordinate """
    for prefix in prefixes:
        for old, current in SURFACE_ALIASES.items():
            if prefix + old in names and prefix + current in names:
                raise ValueError(f"give only one of {prefix}{current} and {prefix}{old}")


def resolve_surface_values(values):
    """ translates legacy keys at the boundary of a single-planet calculation """
    if not any(old in values for old in SURFACE_ALIASES):
        return values
    check_surface_names(values)
    return {SURFACE_ALIASES.get(name, name): value for name, value in values.items()}


def get_surface_value(theta, fixed, name, default=None):
    """ reads a sampled or fixed value, including the spellings used by older runs """
    name = get_surface_name(name)
    for values in (theta, fixed):
        resolved = resolve_surface_values(values)
        if name in resolved:
            return resolved[name]
    return default


def check_cutoff(cutoff):
    """ checks a fixed shortwave break wavelength in microns """
    if cutoff is not None and not 0. < float(cutoff) < np.inf:
        raise ValueError("sw_cutoff_um must be positive and finite")


class ModelValues(dict):
    """ keeps old lookup names readable while exposing only current keys """

    def __missing__(self, name):
        if name in SURFACE_ALIASES:
            return self[SURFACE_ALIASES[name]]
        raise KeyError(name)

    def get(self, name, default=None):
        return super().get(SURFACE_ALIASES.get(name, name), default)
