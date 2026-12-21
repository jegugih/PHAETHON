"""Disk-integrated bare surfaces on the stellar wavelength grid."""
import h5py
import numpy as np
import os
import time
from .band_table import BandTable
from .prediction import Model
from ..parameters.resolution import calculate_orbit
from ..parameters.surface import check_cutoff, get_surface_value, resolve_surface_values
from .radiation import F_DAYSIDE, SIGMA_CGS, PlanckGrid, planck_ratio, get_stellar_grid


MIN_THERMAL_WAVELENGTH = 0.1              # usual lower limit of the thermal integral [um]
N_THERMAL_FRACTION = 400                  # wavelengths in the integral below the cutoff
N_FIXED_POINT = 5                         # minimum iterations for step-albedo energy balance
MAX_SURFACE_STEPS = 50                    # longer cutoffs can overlap the thermal peak
SURFACE_TOLERANCE = 1.e-8                 # maximum relative temperature change per ring
PPM_PER_FRACTION = 1.e6                   # parts per million per unit transit or eclipse depth


class ThermalFraction:
    """ integrates the fraction of blackbody flux below one cutoff for all disk temperatures """

    def __init__(self, cutoff):
        wavelength = np.geomspace(min(MIN_THERMAL_WAVELENGTH, cutoff / 2), cutoff, N_THERMAL_FRACTION)
        self.planck = PlanckGrid(wavelength)
        # Trapezoidal quadrature on the logarithmic wavelength grid in microns.
        self.weights = np.gradient(wavelength)
        self.weights[[0, -1]] *= 0.5

    def __call__(self, temperature):
        with np.errstate(divide="ignore"):
            integral = self.planck(temperature[..., None]) @ self.weights
        flux = SIGMA_CGS * temperature ** 4
        return np.divide(np.pi * integral, flux, out=np.zeros_like(flux), where=flux > 0)


class BareRockForward:
    """ analytic bare rock at full phase, F_p = sum_j W_j eps_lambda pi B_lambda(T_j) over disk nodes mu_j (cosine of
    the stellar zenith angle) with weights W_j (sum 1), each node in local equilibrium, T_j = (4 mu_j)^1/4 T_eq0 [K].
    n_rings None: uniform dayside at mu = f (T_day = (4 f)^1/4 T_eq0, f = 2/3; Wogan et al. 2026). n_rings: Gauss-
    Legendre rings with W = 2 mu dmu, plus thermal beaming f_beam, the fraction of the projected disk that radiates as
    the substellar point (facets facing the star): W = (1 - f_beam) 2 mu dmu + f_beam delta(mu - 1), which raises the
    bolometric flux by 1 + f_beam / 2 (f_beam = 1, the whole disk at the substellar temperature, is the ceiling).
    Parameters A_sw, T_eq0 (or a_Rs), T_eff, Rp_Rs, f_beam (default 0). F_* as in Forward: star (file, dataset) on a
    fine grid, scaled by B(T_eff)/B(T_star) and bolometrically (scaling: (dataset, opacity_dir) of a full-range grid;
    None: no scaling). transit: a Dataset, flat at (Rp/R*)^2 (no atmosphere); eclipse None for the transit alone.
    sw_cutoff_um: step albedo as HELIOS -surface_albedo_cutoff: A_sw below the cutoff, 0 above (emissivity eps
    1 - A_sw and 1; without a cutoff a grey albedo, eps = 1 - A_sw). Then sigma T^4 [1 - A_sw g(T)] = 4 mu sigma T_eq0^4
    [1 - A_sw f_*], with f_* and g(T) the stellar and thermal fractions below the cutoff (f_* from the full-range grid;
    needs scaling) """

    def __init__(self, star, temperature_star, eclipse, scaling=None, f=F_DAYSIDE, fixed=None, sw_cutoff_um=None,
                 n_rings=None, transit=None, *, albedo_cutoff_um=None):
        self.eclipse, self.transit, self.fixed = eclipse, transit, dict(fixed or {})
        # A geometric transit does not use the disk quadrature or the stellar spectrum.
        if star is None:
            if eclipse is not None or transit is None:
                raise ValueError("a transit-only BareRock needs transit data and eclipse=None")
            return

        self.T_star, self.f = float(temperature_star), f
        if albedo_cutoff_um is not None:
            if sw_cutoff_um is not None:
                raise ValueError("give only one of sw_cutoff_um and albedo_cutoff_um")
            sw_cutoff_um = albedo_cutoff_um
        check_cutoff(sw_cutoff_um)
        self.cutoff = sw_cutoff_um
        if self.cutoff is not None and scaling is None:
            raise ValueError("sw_cutoff_um needs scaling (the full-range stellar grid)")
        # Reuse only the input spectrum. All band projections belong to this dataset.
        group = star[1].strip("/").split("/")[0]
        self.F_star = get_stellar_grid(*star)
        self.lam = get_stellar_grid(star[0], group + "/lambda", 1.e4)
        self.dlam = np.gradient(self.lam)
        # the wavelengths the bands weigh: the fluxes are only needed there
        self.band_columns = self.band_table = None
        if eclipse is not None:
            weights = eclipse.calculate_weight_matrix(self.lam, self.dlam)
            self.band_columns = np.flatnonzero(weights.any(axis=0))
            self.band_weights = weights[:, self.band_columns]
            self.band_lam = self.lam[self.band_columns]
            self.band_planck = PlanckGrid(self.band_lam)
        # Gauss-Legendre rings in mu on [0, 1], weights 2 mu dmu
        self.ring_mu = self.ring_weight = None
        if n_rings is not None:
            x, w = np.polynomial.legendre.leggauss(n_rings)
            self.ring_mu = 0.5 * (x + 1.0)
            self.ring_weight = self.ring_mu * w
        self.thermal_fraction = None if self.cutoff is None else ThermalFraction(self.cutoff)
        # bolometric scaling of the star, and its spectrum on the full-range grid for f_*
        self.star_factor = 1.0
        if scaling is not None:
            F_full = get_stellar_grid(star[0], scaling[0])
            gas_table = next(name for name in sorted(os.listdir(scaling[1]))
                             if name.endswith("_opac_ip_kdistr.h5") and not name.startswith("CIA"))
            with h5py.File(os.path.join(scaling[1], gas_table), "r") as h:
                width_cm = np.asarray(h["wavelength width of bins"][:], float)
            self.star_factor = SIGMA_CGS * self.T_star ** 4 / np.sum(F_full * width_cm)
            group = scaling[0].strip("/").split("/")[0]
            self.lam_full = get_stellar_grid(star[0], group + "/lambda", 1.e4)
            self.F_full = F_full * width_cm

    def get_parameter(self, theta, name):
        """ returns a parameter: from theta, fixed, then the defaults (T_eq0 from a_Rs and T_eff if given) """
        if name in ("sw_cutoff_um", "albedo_cutoff_um"):
            return get_surface_value(theta, self.fixed, name, self.cutoff)
        if name in ("A_sw", "A_s"):
            value = get_surface_value(theta, self.fixed, name, 0.)
        elif name in theta:
            value = theta[name]
        elif name in self.fixed:
            value = self.fixed[name]
        else:
            value = None
        if value is not None:
            return value if isinstance(value, np.ndarray) and value.ndim == 2 else float(value)
        if name == "T_eq0" and ("a_Rs" in theta or "a_Rs" in self.fixed):
            return calculate_orbit(name, self.get_parameter(theta, "T_eff"), self.get_parameter(theta, "a_Rs"))
        if name == "T_eff":
            return self.T_star
        if name == "f_beam":
            return 0.0
        raise KeyError(name)

    def make_disk_quadrature(self, theta):
        """ returns the nodes mu and weights W (sum 1) of the full-phase disk """
        f_beam = self.get_parameter(theta, "f_beam")
        if self.ring_mu is None:
            if np.any(f_beam > 0):
                raise ValueError("thermal beaming needs the ring dayside (n_rings)")
            return np.array([self.f]), np.array([1.0])
        weights = (1.0 - f_beam) * self.ring_weight
        return np.append(self.ring_mu, 1.0), np.concatenate((weights, np.atleast_1d(f_beam)), axis=-1)

    def calculate_stellar_fraction(self, theta):
        """ returns f_*, the fraction of the stellar flux below the albedo cutoff """
        cutoff = self.get_parameter(theta, "sw_cutoff_um")
        if cutoff is None:
            return 1.
        check_cutoff(cutoff)
        if not hasattr(self, "F_full"):
            raise ValueError("sw_cutoff_um needs scaling (the full-range stellar grid)")
        w = self.F_full * planck_ratio(self.lam_full, self.get_parameter(theta, "T_eff"), self.T_star)
        short = w[..., self.lam_full < cutoff]
        return short.sum(axis=-1, keepdims=w.ndim > 1) / w.sum(axis=-1, keepdims=w.ndim > 1)

    def calculate_bond_albedo(self, theta):
        """ returns the Bond albedo: A_sw f_* with the step albedo, A_sw without """
        A = self.get_parameter(theta, "A_sw")
        return A * self.calculate_stellar_fraction(theta)

    def calculate_thermal_fraction(self, T):
        """ returns g(T), the fraction of sigma T^4 a blackbody at T [K] emits below the albedo cutoff """
        if self.thermal_fraction is None:
            return np.ones_like(T)
        return self.thermal_fraction(T)

    def prepare_band_table(self, t_min, t_max, step):
        """Opt into linear interpolation for likelihoods. Kept spectra use direct quadrature."""
        if self.eclipse is not None:
            self.band_table = BandTable((t_min, t_max, step), self.band_lam, self.band_weights,
                                        self.cutoff, self.calculate_thermal_fraction)

    def calculate_temperatures(self, theta, mu):
        """ returns the local equilibrium temperatures [K] at the disk nodes mu """
        return self._temperatures(theta, mu, table=None)

    def _temperatures(self, theta, mu, table):
        T_black = (4.0 * mu) ** 0.25 * self.get_parameter(theta, "T_eq0")
        cutoff = self.get_parameter(theta, "sw_cutoff_um")
        if cutoff is None:
            return T_black
        A = self.get_parameter(theta, "A_sw")
        f_star = self.calculate_stellar_fraction(theta)
        # A sampled cutoff changes both the absorbed starlight and the emitted thermal flux.
        thermal_fraction = self.thermal_fraction if cutoff == self.cutoff else ThermalFraction(cutoff)
        T = T_black * (1 - A * f_star) ** 0.25
        converged = False
        for step in range(1, MAX_SURFACE_STEPS + 1):
            if table is None:
                fraction = thermal_fraction(T)
            elif table.covers(T):
                fraction = np.interp(T, table.grid, table.fraction)
            else:
                return None
            updated = T_black * ((1 - A * f_star) / (1 - A * fraction)) ** 0.25
            if step >= N_FIXED_POINT:
                # Stop each row independently so batch order cannot affect the result.
                updated = np.where(converged, T, updated)
                converged = np.all(np.abs(updated - T) <= SURFACE_TOLERANCE * updated, axis=-1, keepdims=True)
                if np.all(converged):
                    return updated
            T = updated
        raise FloatingPointError("bare surface did not reach radiative equilibrium")

    def _eclipse(self, theta, rp_rs, keep, fields):
        mu, weight = self.make_disk_quadrature(theta)
        cutoff = self.get_parameter(theta, "sw_cutoff_um")
        # A band table is valid only at the break wavelength used to build it.
        table = None if keep or cutoff != self.cutoff else self.band_table
        temperatures = self._temperatures(theta, mu, table)
        if table is not None and (temperatures is None or not table.covers(temperatures)):
            # Replay a mixed batch point by point, so only uncovered samples switch to direct integration.
            if np.ndim(rp_rs) > 0:
                return False
            # Restart all fixed-point steps, including any that were inside the grid.
            table = None
            temperatures = self.calculate_temperatures(theta, mu)
        albedo = self.get_parameter(theta, "A_sw")
        lam = self.lam if keep else self.band_lam
        star = self.F_star if keep else self.F_star[self.band_columns]
        star = star * self.star_factor * planck_ratio(lam, self.get_parameter(theta, "T_eff"), self.T_star)
        scale = PPM_PER_FRACTION * rp_rs ** 2
        if table is not None:
            planet_bands = table.planet_flux(temperatures, weight, albedo)
        else:
            emissivity = 1 - albedo if cutoff is None else np.where(lam < cutoff, 1 - albedo, 1.)
            planck = PlanckGrid(lam) if keep else self.band_planck
            # A perfectly reflecting shortwave band can leave zero absorbed flux.
            with np.errstate(divide="ignore"):
                disk = weight @ planck(temperatures[:, None])
            planet = emissivity * np.pi * disk * 1e4
            if keep:
                fields["eclipse_spectrum"] = (lam, scale * planet / star)
                planet, star = planet[self.band_columns], star[self.band_columns]
            planet_bands = self.band_weights @ planet
        fields.update(T_surface=np.sum(weight * temperatures ** 4, axis=-1) ** 0.25,
                      f=np.sum(weight * mu, axis=-1), eclipse=scale * planet_bands / (star @ self.band_weights.T))
        return True

    @property
    def supports_batch(self):
        """ batch likelihoods use geometric transits or precomputed emission tables """
        return self.eclipse is None or self.band_table is not None

    def calculate_batch(self, theta):
        """ returns the band depths of a batch or requests scalar evaluation outside the table """
        start = time.perf_counter()
        count = len(next(iter(theta.values())))
        if not self.supports_batch:
            return None

        theta = resolve_surface_values(theta)
        if self.eclipse is not None:
            if "sw_cutoff_um" in theta or self.get_parameter({}, "sw_cutoff_um") != self.cutoff:
                return None

        # Leading sample axis, trailing wavelength or ring axis.
        columns = {name: np.asarray(values, float).reshape(count, 1) for name, values in theta.items()}
        radius = np.broadcast_to(self.get_parameter(columns, "Rp_Rs"), (count, 1))
        if not np.all(np.isfinite(radius) & (radius >= 0)):
            return None
        fields = dict(eclipse=None, transit=None, T_surface=np.nan, f=np.nan)
        if self.eclipse is not None:
            # Explicit columns keep the sample axis even with fixed temperatures or albedos.
            for name in ("T_eff", "T_eq0", "A_sw", "f_beam"):
                columns[name] = np.broadcast_to(self.get_parameter(columns, name), (count, 1))
            if not self._eclipse(columns, radius, False, fields):
                return None
        if self.transit is not None:
            fields["transit"] = np.broadcast_to(PPM_PER_FRACTION * radius ** 2, (count, len(self.transit)))

        # The time per point is averaged over the batch.
        for name in ("T_surface", "f"):
            fields[name] = np.broadcast_to(fields[name], (count,))
        fields["runtime"] = np.full(count, (time.perf_counter() - start) / count)
        return Model(**fields)

    def __call__(self, theta, keep=False):
        """ returns the Model (band depths in ppm). keep: attach the eclipse spectrum """
        t_start = time.time()
        rp_rs = self.get_parameter(theta, "Rp_Rs")
        if not np.isfinite(rp_rs) or rp_rs < 0:
            return None
        fields = dict(prescribed=False, climate_status="not_run", converged=True, residual=None,
                      T_surface=np.nan, p_surface=0.0, f=np.nan, T_scale=None,
                      eclipse=None, transit=None)
        if self.eclipse is not None:
            cutoff = self.get_parameter(theta, "sw_cutoff_um")
            if cutoff is not None and not 0. < cutoff < np.inf:
                return None
            self._eclipse(theta, rp_rs, keep, fields)
        if self.transit is not None:
            # no atmosphere: (Rp/R*)^2 in every band
            depth_ppm = PPM_PER_FRACTION * rp_rs ** 2
            fields["transit"] = np.full(len(self.transit), depth_ppm)
            if keep:
                # A straight line through the band limits describes the full spectrum.
                limits_um = np.array([min(band.lo for band in self.transit.bands),
                                      max(band.hi for band in self.transit.bands)])
                fields["transit_spectrum"] = (limits_um, np.full_like(limits_um, depth_ppm))
        fields["runtime"] = time.time() - t_start
        return Model(**fields)

    def close(self):
        """ frees nothing (no GPU memory) """
