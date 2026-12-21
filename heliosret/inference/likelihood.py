""" combines independent observations after checking each climate """
import numpy as np


def accepts_climate(model, policy):
    """ applies the residual threshold only to climates that missed convergence """
    if model is None:
        return False
    if model.converged or policy == "accept":
        return True
    if getattr(model, "planets", None):
        return all(accepts_climate(planet, policy) for planet in model.planets.values())
    return (isinstance(policy, (int, float)) and model.residual is not None
            and np.isfinite(model.residual) and model.residual <= policy)


def calculate_observation_terms(theta, prediction, data):
    """ returns each dataset's normalized log likelihood, including offsets and jitter """
    terms = {}
    for kind in ("eclipse", "transit"):
        dataset = getattr(data, kind)
        if dataset is None:
            continue
        depths = getattr(prediction, kind)
        if depths is None:
            raise ValueError(f"missing {kind} model prediction")
        if np.ndim(depths) == 1:
            offsets, jitter = dataset.get_offsets(theta), dataset.get_jitter(theta)
        else:
            offsets = dataset.noise.calculate_offsets(theta, len(depths))
            jitter = dataset.noise.calculate_jitter(theta, len(depths))
        terms[kind] = dataset.calculate_loglike(depths + offsets, jitter)
    return terms


def data_loglike(forward, model, theta):
    """ sums observation terms with sampled values overriding fixed noise parameters """
    return float(sum(calculate_observation_terms({**forward.fixed, **theta}, model, forward).values()))
