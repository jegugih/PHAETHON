"""FastChem settings for coupled HELIOS columns and prescribed temperature profiles."""
import numpy as np

from .networks import get_solver
from .species import get_fastchem_name


def chemistry_settings(settings, gases, profile):
    """Validate the serializable user options before GPU allocation."""
    config = dict(elements="asplund_2021.dat", condensation="none", free_gases=[])
    config.update(settings)
    unknown = set(config) - {"elements", "condensation", "free_gases", "data_directory", "element_budget"}
    if unknown:
        raise ValueError(f"unknown equilibrium options {sorted(unknown)}")
    if config["condensation"] not in ("none", "rainout", "equilibrium"):
        raise ValueError("equilibrium condensation must be none, rainout or equilibrium")
    free = config["free_gases"]
    if not isinstance(free, (list, tuple)) or len(set(free)) != len(free) or not set(free) < set(gases):
        raise ValueError("free_gases must be distinct model gases with at least one equilibrium gas left")
    if free and profile == "rce":
        raise ValueError("free_gases overrides require a prescribed temperature profile")
    if not isinstance(config.get("element_budget", True), bool):
        raise ValueError("element_budget must be a boolean")
    if free:
        config.setdefault("element_budget", True)
    config["free_gases"] = list(free)
    return config


def equilibrium_options(config, values):
    """Convert the abundance parameters to HELIOS-EOS chemistry arguments."""
    metallicity, ratio = 10. ** float(values["log_Z"]), float(values["C_O"])
    if not (0 < metallicity < np.inf and 0 < ratio < np.inf):
        raise ValueError("metallicity and C/O must be positive and finite")
    return dict({k: v for k, v in config.items() if k != "free_gases" and
                 (k != "element_budget" or config.get("free_gases"))},
                metallicity=metallicity, c_to_o=ratio, strict=True)


def normalize_profiles(profiles, overrides):
    """Keep the prescribed VMRs exact, conserving the ratios of the other active gases."""
    remainder = 1. - sum(overrides.values())
    if not 0. < remainder <= 1. or any(x < 0. for x in overrides.values()):
        raise ValueError("invalid sum of prescribed gas abundances")
    retained = {gas: x for gas, x in profiles.items() if gas not in overrides}
    total = sum(retained.values())
    if np.any(~np.isfinite(total)) or np.any(total <= 0):
        raise ValueError("empty or invalid equilibrium mixture")
    result = {gas: x * (remainder / total) for gas, x in retained.items()}
    result.update({gas: np.full_like(total, x, dtype=float) for gas, x in overrides.items()})
    return result


def prescribed_profiles(gases, options, temperature, pressure_bar, overrides):
    """Evaluate FastChem bottom up. HELIOS tabulates the resulting VMRs in log pressure."""
    from source.chemistry import FASTCHEM_ALIASES
    if overrides and options.get("element_budget", True):
        from .element_budget import calculate_profiles
        return calculate_profiles(gases, options, temperature, pressure_bar, overrides)
    solver = get_solver(options)
    indices = {}
    for gas in gases:
        if gas in overrides:
            continue
        symbol = get_fastchem_name(gas)
        if symbol not in solver.index:
            symbol = FASTCHEM_ALIASES.get(symbol, symbol)
        if symbol not in solver.index:
            raise ValueError(f"FastChem has no {symbol} for {gas} with these elements")
        indices[gas] = solver.index[symbol]
    if len(set(indices.values())) != len(indices):
        raise ValueError("duplicate FastChem gas in equilibrium mixture")
    fractions, _, _ = solver.calculate_gas(temperature, pressure_bar * 1e6)
    if np.any(solver.last_failed):
        raise FloatingPointError("FastChem failed at a prescribed pressure")
    return normalize_profiles({gas: fractions[:, i] for gas, i in indices.items()}, overrides)
