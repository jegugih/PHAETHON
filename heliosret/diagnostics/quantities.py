""" gas fractions and derived quantities for prior and posterior draws """
import numpy as np


MIN_MIXING_RATIO = 1e-30        # floor of the mixing ratios in the derived log quantities


def calculate_mixing_ratios(retrieval, parameters, planet=None):
    """ returns mixing ratios, surface pressures [bar] and the accepted draws for one planet """
    from ..parameters.composition import composition_columns
    settings = retrieval.find_planet() if planet is None else planet
    n_draws = len(next(iter(parameters.values())))
    values = settings.fixed
    for name in settings.model.list_parameters(settings.composition_type, settings.fill):
        key = settings.make_name(name)
        if key in parameters:
            values[name] = np.asarray(parameters[key], float)
    gases = settings.model.gases
    fractions, pressure, accepted, _ = composition_columns(
        gases, settings.composition_type, values, settings.fill, (settings.composition or {}).get("clr_x_min"))
    columns = [np.broadcast_to(fractions.get(gas, 0.), n_draws) for gas in gases]
    return np.column_stack(columns), np.broadcast_to(pressure, n_draws), np.broadcast_to(accepted, n_draws)


def calculate_quantities(retrieval, parameters):
    """ derives partial pressures [bar], mixing ratios and mean molar masses [g/mol] by planet """
    from ..chemistry import species
    quantities = {name: np.asarray(values, float) for name, values in parameters.items()}
    for planet in retrieval.list_planets():
        # Equilibrium mixing ratios depend on the solved pressure profile.
        if not planet.has_uniform_composition:
            continue
        fractions, pressure, _ = calculate_mixing_ratios(retrieval, parameters, planet)
        floored = np.maximum(fractions, MIN_MIXING_RATIO)
        for column, gas in enumerate(planet.model.gases):
            quantities.setdefault(planet.make_name("log_p_" + gas), np.log10(floored[:, column] * pressure))
            quantities.setdefault(planet.make_name("log_x_" + gas), np.log10(floored[:, column]))
        quantities.setdefault(planet.make_name("log_p_surf"), np.log10(pressure))
        quantities[planet.make_name("mu")] = fractions @ np.array([species.get_mass(g) for g in planet.model.gases])
    return quantities
