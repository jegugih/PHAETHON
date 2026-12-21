""" Eclipse and transit data: bands (top-hat bins or filter throughputs), photon-counting band averages. Wavelengths in
um, depths in ppm. """
import numpy as np
from scipy.sparse import csr_matrix

FILTER_MIN_FRACTION = 1e-3      # a filter's band [lo, hi]: where its throughput exceeds this fraction of the maximum


class Band:
    """ top-hat [lo, hi], or a throughput curve (lam_um, throughput) """

    def __init__(self, lo, hi, curve=None, name=None):
        self.lo, self.hi, self.name = float(lo), float(hi), name
        self.curve = self.throughput = None
        if curve is not None:
            # the cumulative integral of the throughput on its wavelengths
            x, throughput = (np.asarray(c, float) for c in curve)
            self.throughput = (x, throughput)
            order = np.argsort(x)
            x, throughput = x[order], np.clip(throughput[order], 0.0, None)
            self.curve = (x, np.concatenate([[0.0], np.cumsum(0.5 * (throughput[1:] + throughput[:-1]) * np.diff(x))]))

    @classmethod
    def from_filter_file(cls, path, unit="angstrom", name=None, min_fraction=FILTER_MIN_FRACTION):
        """ returns the Band of a file with two columns (wavelength, throughput), as from the SVO filter service; unit
        'angstrom' or 'um' """
        x, throughput = np.loadtxt(path, usecols=(0, 1), unpack=True)
        x = x * (1e-4 if unit == "angstrom" else 1.0)
        inside = x[throughput > min_fraction * throughput.max()]
        return cls(inside.min(), inside.max(), curve=(x, throughput), name=name or path)

    def get_description(self):
        """ returns the band as a dict of numbers and lists """
        curve = None if self.throughput is None else [list(map(float, values)) for values in self.throughput]
        return dict(lo=self.lo, hi=self.hi, name=self.name, curve=curve)

    def calculate_cumulative_throughput(self, x):
        """ returns the integral of the throughput from -inf to x [um] """
        if self.curve is None:
            return np.clip(x, self.lo, self.hi) - self.lo
        return np.interp(x, *self.curve)

    def calculate_weights(self, edges):
        """ returns the mean throughput in each model bin between consecutive edges [um] """
        return np.diff(self.calculate_cumulative_throughput(edges)) / np.diff(edges)


def calculate_edges(lam, dlam):
    """ returns the bin edges [um] of bin centers lam and widths dlam [um] """
    lam, dlam = np.asarray(lam, float), np.asarray(dlam, float)
    return np.append(lam - dlam / 2, lam[-1] + dlam[-1] / 2)


MIN_SPARSE_SIZE = 4096    # minimum number of matrix entries for sparse projection
MAX_DENSITY = 0.25        # maximum fraction of nonzero weights for sparse projection


class BandProjection:
    """ projects an ordered set of bands on the last model grid """

    def __init__(self, bands):
        self.bands = list(bands)
        self._grid = self._projection = None

    @property
    def range_um(self):
        return min(b.lo for b in self.bands), max(b.hi for b in self.bands)

    def find_wavelength_range(self):
        """ returns (lower, upper) [um] of all wavelengths the bands weight (a filter's whole throughput curve) """
        return (min(b.lo if b.curve is None else b.curve[0][0] for b in self.bands),
                max(b.hi if b.curve is None else b.curve[0][-1] for b in self.bands))

    def calculate_weight_matrix(self, lam, dlam):
        """ returns the photon-counting weights (throughput x lambda x dlambda) of each band on a model grid of bin
        centers lam and widths dlam [um] """
        # Retain one grid per dataset. Copies also catch in-place changes of caller arrays.
        if self._grid is not None:
            centers, widths, weights = self._grid
            if np.array_equal(centers, lam) and np.array_equal(widths, dlam):
                return weights
        centers, widths = np.array(lam, float), np.array(dlam, float)
        edges = calculate_edges(centers, widths)
        throughputs = np.array([band.calculate_weights(edges) for band in self.bands])
        weights = throughputs * (centers * widths)[None, :]
        empty = [str(b.name or (b.lo, b.hi)) for b, w in zip(self.bands, weights) if w.sum() <= 0]
        if empty:
            raise ValueError("bands outside the model grid ({:.4g}-{:.4g} um): {}".format(edges[0], edges[-1], empty))
        self._grid = centers, widths, weights
        self._projection = None
        return weights

    def _band_projection(self, lam, dlam):
        """Use sparse products for many narrow channels. Keep broad filters dense."""
        weights = self.calculate_weight_matrix(lam, dlam)
        if self._projection is None:
            sparse = (weights.size >= MIN_SPARSE_SIZE
                      and np.count_nonzero(weights) < weights.size * MAX_DENSITY)
            self._projection = csr_matrix(weights) if sparse else weights
        return self._projection

    def calculate_eclipse_depths(self, lam, dlam, F_planet, F_star, rp_rs):
        """ returns the band eclipse depths [ppm], (Rp/R*)^2 int F_p S lam / int F_* S lam, with S the throughput, F_p
        and F_* the planet's and the star's spectral fluxes on the grid lam, dlam [um] and rp_rs = Rp/R* """
        W = self._band_projection(lam, dlam)
        return 1e6 * rp_rs ** 2 * (W @ F_planet) / self.calculate_normalization(W, F_star)

    def calculate_normalization(self, weights, stellar_flux):
        """ checks the band-integrated stellar flux before dividing """
        normalization = weights @ stellar_flux
        if not np.all(np.isfinite(normalization) & (normalization > 0)):
            raise ValueError(f"each {self.kind} band needs a positive finite stellar flux")
        return normalization

    def calculate_transit_depths(self, lam, dlam, depth, F_star):
        """ returns the band transit depths [ppm]: the transit depth on the grid lam, dlam [um] averaged with the
        weights F_* S lambda (F_* the stellar spectral flux, S the throughput) """
        # Apply the stellar spectrum to vectors so changes in the star cost O(n_wavelength).
        W = self._band_projection(lam, dlam)
        normalization = self.calculate_normalization(W, F_star)
        return 1e6 * (W @ (F_star * depth)) / normalization
