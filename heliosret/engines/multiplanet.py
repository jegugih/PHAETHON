""" combines independent planet predictions in observation order """
from copy import copy

import numpy as np

from .resources import close_forward, register_forward
from ..parameters.planetary import DEFAULT_NAMES, ParameterMap


def make_multiplanet_forward(retrieval, data):
    """ builds two engines, using any already allocated for named predictions """
    if retrieval.companion is None:
        raise ValueError("MultiplanetTransit requires a companion model")
    engines = [retrieval.get_planet_forward(index) for index in range(len(data.datasets))]
    forward = MultiplanetForward(*engines, retrieval.prefixes, retrieval.values, data,
                                 names=retrieval.system.names, eclipse_index=retrieval.system.eclipse_index)
    register_forward(forward)
    return forward


def combine_predictions(predictions, names, eclipse_index):
    """ combines climate diagnostics and band depths without modifying the individual predictions """
    # Keep the first planet's single-model fields accessible to older analysis scripts.
    result = copy(predictions[0])
    result.primary, result.companion = predictions
    result.planets = dict(zip(names, predictions, strict=True))
    result.runtime = sum(model.runtime for model in predictions)
    result.transit = np.concatenate([model.transit for model in predictions])
    source = predictions[eclipse_index]
    result.eclipse = getattr(source, "eclipse", None)
    if hasattr(source, "eclipse_spectrum"):
        result.eclipse_spectrum = source.eclipse_spectrum

    # A failed climate without a residual cannot borrow the other planet's residual.
    residuals = [model.residual for model in predictions if model.residual is not None]
    missing = any(not model.converged and model.residual is None for model in predictions)
    result.residual = float(np.max(residuals)) if residuals and not missing else None
    result.converged = all(model.converged for model in predictions)
    result.aborted = any(getattr(model, "aborted", False) for model in predictions)
    result.climate_status = "not_run"
    if not result.converged:
        result.climate_status = "failed"
    elif any(model.climate_status == "converged" for model in predictions):
        result.climate_status = "converged"
    return result


class MultiplanetForward:
    """ evaluates each planet in its own engine before the covariance likelihood """

    def __init__(self, primary, companion, prefixes, fixed, data, *, names=None, eclipse_index=0):
        self.engines = (primary, companion)
        self.names = names or DEFAULT_NAMES
        self.eclipse_index = eclipse_index
        self.eclipse, self.transit = self.engines[eclipse_index].eclipse, data
        self.prefixes, self.fixed = prefixes, dict(fixed)
        self.routes = ParameterMap(prefixes)
        self.primary, self.companion = self.engines

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def __call__(self, theta, keep=False):
        """ returns a combined prediction, rejecting the sample if either planet fails """
        predictions = []
        for engine, values in zip(self.engines, self.routes.split(theta), strict=True):
            if "trace_path" in vars(self):
                engine.trace_path = self.trace_path
            prediction = engine(values, keep=keep)
            if prediction is None:
                return None
            predictions.append(prediction)
        return combine_predictions(predictions, self.names, self.eclipse_index)

    @property
    def warm_starts(self):
        return tuple(getattr(engine, "warm_starts", None) for engine in self.engines)

    @warm_starts.setter
    def warm_starts(self, value):
        for engine, state in zip(self.engines, value or (None, None), strict=True):
            engine.warm_starts = state

    def close(self):
        """ releases both planets' resources """
        try:
            close_forward(self.companion)
        finally:
            close_forward(self.primary)
