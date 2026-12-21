""" draws from the prior with composition constraints """
import numpy as np

from ..diagnostics.quantities import calculate_mixing_ratios
from .sampler import PosteriorSampler


MAX_REJECTED = 1_000_000       # consecutive rejected prior draws before reporting an empty prior
PRIOR_CHUNK = 20000             # prior draws per pass, where a composition prior rejects part of its box


def draw_prior(retrieval, n_draws, seed=None):
    """ returns n_draws draws of the prior as calculate_quantities gives them """
    if n_draws < 1 or not retrieval.priors:
        raise ValueError("draw_prior needs a positive draw count and at least one prior")
    rng = np.random.default_rng(seed)
    # nautilus's own map of the unit cube, a row of uniform numbers per draw
    prior = PosteriorSampler(retrieval.priors).make_prior()
    atmospheres = [planet for planet in retrieval.list_planets() if planet.has_uniform_composition]
    draws, n_accepted, rejected = [], 0, 0
    while n_accepted < n_draws:
        size = min(PRIOR_CHUNK, max(n_draws - n_accepted, rejected))
        points = prior.unit_to_physical(rng.uniform(size=(size, len(prior.keys))))
        chunk = dict(zip(prior.keys, points.T))
        if atmospheres:
            # Keep a draw only if both compositions are physical.
            accepted = np.ones(size, dtype=bool)
            for planet in atmospheres:
                accepted &= calculate_mixing_ratios(retrieval, chunk, planet)[2]
            chunk = {name: values[accepted] for name, values in chunk.items()}
        if not len(next(iter(chunk.values()))):
            rejected += size
            if rejected >= MAX_REJECTED:
                raise ValueError("no accepted composition in a million consecutive prior draws")
            continue
        rejected = 0
        draws.append(chunk)
        n_accepted += len(next(iter(chunk.values())))
    parameters = {name: np.concatenate([chunk[name] for chunk in draws])[:n_draws] for name in prior.keys}
    return retrieval.calculate_quantities(parameters)
