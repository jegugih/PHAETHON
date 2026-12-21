""" describes measured spectra and photometry in band order """
import os
import numpy as np

from .bandpasses import Band, BandProjection
from .noise import NoiseModel, calculate_residuals


class Dataset(BandProjection):
    """ kind 'eclipse' or 'transit'. groups: a label per band (e.g. detector); parameter offset_<label> [ppm] is added
    to the model of that group's bands. err_ppm: symmetric errors, or (lower, upper) errors for a two-piece Gaussian
    (the upper one where the model lies above the data). White noise: parameters jitter_<kind> (all bands) and
    jitter_<label> (a group's bands) [ppm], added in quadrature to the errors """

    def __init__(self, kind, bands, depth_ppm, err_ppm, name=None, groups=None):
        if kind not in ("eclipse", "transit"):
            raise ValueError("kind must be 'eclipse' or 'transit'")
        super().__init__(bands)
        self.kind, self.name = kind, name
        self.depth = np.atleast_1d(np.asarray(depth_ppm, float))
        err = np.asarray(err_ppm, float)
        if err.ndim == 2 or (err.ndim == 1 and len(self.depth) == 1 and err.size == 2):
            self.err_lo, self.err_hi = (np.atleast_1d(e) for e in err.reshape(2, -1))
        else:
            self.err_lo = self.err_hi = np.atleast_1d(err)
        self.err = 0.5 * (self.err_lo + self.err_hi)
        self.groups = np.array([""] * len(self.bands) if groups is None else [str(g) for g in groups])
        if not (len(self.bands) == len(self.depth) == len(self.err) == len(self.groups)):
            raise ValueError("bands, depths, errors and groups differ in length")
        if self.depth.ndim != 1 or not np.all(np.isfinite(self.depth)):
            raise ValueError("expected finite depths in a one-dimensional array")
        for errors in (self.err_lo, self.err_hi):
            if errors.shape != self.depth.shape or not np.all(np.isfinite(errors) & (errors > 0)):
                raise ValueError("expected a positive finite error on both sides of every depth")
        self.noise = NoiseModel(kind, self.groups)

    @classmethod
    def from_bins(cls, kind, lo_um, hi_um, depth_ppm, err_ppm, name=None, groups=None):
        """ returns the Dataset of top-hat bins [lo_um, hi_um] """
        return cls(kind, [Band(lo, hi) for lo, hi in zip(lo_um, hi_um, strict=True)], depth_ppm, err_ppm, name, groups)

    @classmethod
    def from_file(cls, kind, path, name=None):
        """ returns the Dataset of a file with the columns lo [um], hi [um], depth [ppm], error [ppm] and optionally a
        group label """
        with open(path) as file:
            rows = [line.split() for line in file if line.strip() and not line.lstrip().startswith("#")]
        lo, hi, depth, err = (np.array([float(row[i]) for row in rows]) for i in range(4))
        groups = [row[4] if len(row) > 4 else "" for row in rows]
        return cls.from_bins(kind, lo, hi, depth, err, name or path, groups)

    @classmethod
    def from_photometry(cls, kind, filter_path, depth_ppm, err_ppm, unit="angstrom", name=None, group=""):
        """ returns the Dataset of one filter; err_ppm: a number, or (lower, upper) """
        err = np.asarray(err_ppm, float).reshape(-1, 1) if np.size(err_ppm) == 2 else [float(err_ppm)]
        band = Band.from_filter_file(filter_path, unit, name or os.path.splitext(os.path.basename(filter_path))[0])
        return cls(kind, [band], [depth_ppm], err, name or filter_path, [group])

    @classmethod
    def concatenate(cls, *datasets):
        """ returns one Dataset of the bands of datasets of the same kind """
        from .covariance import MultiplanetTransit
        if any(isinstance(d, MultiplanetTransit) for d in datasets):
            raise ValueError("concatenate each planet separately before pairing transit data")
        kinds = {d.kind for d in datasets}
        if len(kinds) != 1:
            raise ValueError("datasets of different kinds")
        return cls(kinds.pop(), [b for d in datasets for b in d.bands], np.concatenate([d.depth for d in datasets]),
                   np.array([np.concatenate([d.err_lo for d in datasets]),
                             np.concatenate([d.err_hi for d in datasets])]),
                   "+".join(str(d.name) for d in datasets), np.concatenate([d.groups for d in datasets]))

    def get_description(self):
        """ returns the dataset as a dict of numbers, strings and lists (from_description reads it) """
        return dict(kind=self.kind, name=self.name, depth=self.depth.tolist(), err_lo=self.err_lo.tolist(),
                    err_hi=self.err_hi.tolist(), groups=[str(group) for group in self.groups],
                    bands=[band.get_description() for band in self.bands])

    @classmethod
    def from_description(cls, description):
        """ returns the Dataset of a description (get_description) """
        if "covariance_ppm2" in description:
            from .covariance import MultiplanetTransit
            return MultiplanetTransit(Dataset.from_description(description["primary"]),
                                      Dataset.from_description(description["companion"]),
                                      description["covariance_ppm2"], description.get("baseline_sigma_ppm"))
        bands = [Band(band["lo"], band["hi"], band["curve"], band["name"]) for band in description["bands"]]
        return cls(description["kind"], bands, description["depth"], [description["err_lo"], description["err_hi"]],
                   description["name"], description["groups"])

    @property
    def offset_names(self):
        return list(self.noise.offsets)

    def get_offsets(self, theta):
        """ returns each band's offset [ppm] """
        return self.noise.calculate_offsets(theta)

    def get_jitter(self, theta):
        """ returns white noise [ppm] or None """
        return self.noise.calculate_jitter(theta)

    def __len__(self):
        return len(self.depth)

    def calculate_chi2(self, model_ppm, jitter_ppm=None):
        """ returns the squared residual sum using the likelihood's error model """
        residual, _ = calculate_residuals(model_ppm, jitter_ppm, self)
        return np.sum(residual ** 2, axis=-1)

    def calculate_loglike(self, model_ppm, jitter_ppm=None):
        """ returns the normalized two-piece Gaussian log likelihood of one or many predictions """
        residual, width = calculate_residuals(model_ppm, jitter_ppm, self)
        normalization = np.sum(np.log(np.sqrt(2 * np.pi) * width), axis=-1)
        loglike = -0.5 * np.sum(residual ** 2, axis=-1) - normalization
        return float(loglike) if np.ndim(loglike) == 0 else loglike


def make_band_dataset(kind, bands):
    """ returns the Dataset a spectrum is computed for: bands itself if a Dataset, one band over a (lower, upper)
    range [um], None for None """
    if bands is None or isinstance(bands, Dataset):
        return bands
    lower, upper = bands
    return Dataset.from_bins(kind, [lower], [upper], [0.0], [1.0], name="{}-{} um".format(lower, upper))
