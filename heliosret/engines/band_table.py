"""Optional temperature interpolation of bare-surface band integrals."""
import numpy as np

from .radiation import calculate_planck_radiance

TABLE_ROWS = 128              # temperatures in each temporary block of Planck spectra


def temperature_range(t_min, t_max, step):
    """Validate the limits in kelvin before creating a grid."""
    if not np.all(np.isfinite([t_min, t_max, step])) or not (0 < t_min < t_max and step > 0):
        raise ValueError("band_table needs 0 < minimum < maximum and a positive step, in K")
    return float(t_min), float(t_max), float(step)


class BandTable:
    """Tabulate the blackbody signal on each side of a step in emissivity.

    Only the planet is tabulated. The stellar spectrum, radius, albedo, ring
    weights and beaming can all vary independently between likelihood calls.
    """

    def __init__(self, limits, lam, weights, cutoff, thermal_fraction):
        low, high, step = temperature_range(*limits)
        count = int(np.ceil((high - low) / step)) + 1
        self.grid = np.linspace(low, high, count)
        below = np.ones(len(lam), bool) if cutoff is None else lam < cutoff
        self.short = np.empty((count, len(weights)))
        self.long = np.empty_like(self.short)
        self.fraction = np.empty(count) if cutoff is not None else None
        # Bound the temporary Planck spectra independently of temperature resolution.
        short, long = weights[:, below].T, weights[:, ~below].T
        for start in range(0, count, TABLE_ROWS):
            rows = slice(start, start + TABLE_ROWS)
            temperatures = self.grid[rows]
            with np.errstate(over="ignore"):
                flux = np.pi * 1e4 * calculate_planck_radiance(lam[None, :], temperatures[:, None])
            self.short[rows] = flux[:, below] @ short
            self.long[rows] = flux[:, ~below] @ long
            if self.fraction is not None:
                self.fraction[rows] = thermal_fraction(temperatures)

    def covers(self, temperatures):
        return np.all((temperatures >= self.grid[0]) & (temperatures <= self.grid[-1]))

    def planet_flux(self, temperatures, weights, albedo):
        """Interpolate each ring's two band integrals, then integrate over the disk."""
        left = np.maximum(0, np.searchsorted(self.grid, temperatures) - 1)
        fraction = (temperatures - self.grid[left]) / (self.grid[left + 1] - self.grid[left])
        low, high = weights * (1 - fraction), weights * fraction
        # Contract over the ring axis only. The leading dimension can be a batch of samples.
        def integrate(table):
            if temperatures.ndim == 1:
                return low @ table[left] + high @ table[left + 1]
            return (np.einsum("...r,...rb->...b", low, table[left])
                    + np.einsum("...r,...rb->...b", high, table[left + 1]))

        short, long = integrate(self.short), integrate(self.long)
        return (1 - albedo) * short + long
