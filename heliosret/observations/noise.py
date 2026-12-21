""" observation group offsets and independent white noise [ppm] """
import numpy as np


class NoiseModel:
    """ maps offset and jitter parameters to bands for one point or many samples """

    def __init__(self, kind, groups):
        self.count = len(groups)
        masks = {group: groups == group for group in sorted(set(groups) - {""})}
        self.offsets = {"offset_" + group: mask for group, mask in masks.items()}
        # A group with the dataset's name refers to the same global jitter parameter.
        self.jitters = {"jitter_" + kind: slice(None)}
        self.jitters.update({"jitter_" + group: mask for group, mask in masks.items() if group != kind})

    def calculate_offsets(self, theta, n_samples=None):
        """ returns signed offsets [ppm] in band order """
        shape = (self.count,) if n_samples is None else (n_samples, self.count)
        offsets = np.zeros(shape)
        for name, bands in self.offsets.items():
            if name in theta:
                offsets[..., bands] = np.asarray(theta[name], float)[..., None]
        return offsets

    def calculate_jitter(self, theta, n_samples=None):
        """ adds independent variances [ppm²] and returns standard deviations [ppm] """
        shape = (self.count,) if n_samples is None else (n_samples, self.count)
        variance = None
        for name, bands in self.jitters.items():
            if name in theta:
                if variance is None:
                    variance = np.zeros(shape)
                variance[..., bands] += np.asarray(theta[name], float)[..., None] ** 2
        return None if variance is None else np.sqrt(variance)


def calculate_residuals(model_ppm, jitter_ppm, data):
    """ returns standardized residuals and the two-piece Gaussian normalization width [ppm] """
    lower, upper = data.err_lo, data.err_hi
    if jitter_ppm is not None:
        variance = np.square(jitter_ppm)
        lower, upper = np.sqrt(lower ** 2 + variance), np.sqrt(upper ** 2 + variance)
    sigma = np.where(model_ppm > data.depth, upper, lower)
    return (data.depth - model_ppm) / sigma, 0.5 * (lower + upper)
