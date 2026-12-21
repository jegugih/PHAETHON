"""Common cgs and SI constants, redistribution, blackbody spectra and stellar flux."""
from functools import lru_cache
import h5py
import numpy as np
import os
from .. import HELIOS_DIR
from ..io.tables import get_file_version


MAX_STELLAR_GRIDS = 8         # recent stellar datasets kept per process
R_SUN_M = 6.957e8
R_JUP_M = 7.1492e7
AU_M = 1.495978707e11
H_CGS, C_CGS, K_B_CGS, SIGMA_CGS = 6.62607015e-27, 2.99792458e10, 1.380649e-16, 5.670374419e-5
SIGMA_SI, R_GAS = 5.670374419e-8, 8.314462618
G_CGS, M_EARTH_G = 6.67430e-8, 5.9722e27             # cm^3 g^-1 s^-2, g
KOLL_C_D, KOLL_N_LW = 1.9e-3, 2.0        # Koll (2022): drag coefficient, pressure-broadened lines

# R / c_p of the pure gases near 300 K (kappa "constant"); mixture: 1 / sum(x_i / kappa_i) (molar heat capacities add)
KAPPA = {"N2": 0.2857, "O2": 0.2827, "H2": 0.2885, "CO": 0.2857, "CO2": 0.2242, "H2O": 0.2474, "SO2": 0.2085,
         "CH4": 0.2330, "NH3": 0.2367, "H2S": 0.2431, "O3": 0.2121, "N2O": 0.2154, "He": 0.4, "Ar": 0.4}
F_DAYSIDE = 2.0 / 3.0                     # redistribution factor of a dayside without heat transport
CHI_DEFAULT = 0.2                         # Koll's heat-engine efficiency without log_chi in theta or fixed
K_F_DEFAULT = 2.0                         # k of Koll's f formula without log_k_f or HELIOS settings (HELIOS's default)


def koll_epsilon(f):
    """ redistribution efficiency eps of f = 2/3 - 5/12 eps (Cowan & Agol 2011; Koll 2022) """
    return float(np.clip((2.0 / 3.0 - f) * 12.0 / 5.0, 0.0, 1.0))


def calculate_temperature_scale(theta, mode, f):
    """ returns s, the transmission/dayside temperature ratio of a coupled limb mode at the redistribution factor f.
    terminator: T^4 = (T_day^4 + T_night^4) / 2 with T_night^4 / T_day^4 = (eps / 4) / f; global: T^4 / T_day^4 =
    (1/4) / f; free: T_scale of theta; a number: itself """
    if mode == "dayside":
        return 1.0
    if mode == "terminator":
        return ((f + koll_epsilon(f) / 4.0) / (2.0 * f)) ** 0.25
    if mode == "global":
        return (0.25 / f) ** 0.25
    if mode == "free":
        return float(theta["T_scale"])
    return float(mode)


def koll_k(chi, mu, g_si, radius_m, C_d=KOLL_C_D, n_lw=KOLL_N_LW):
    """ k of Koll (2022) Eq. 9, k = (L g / (chi beta c_p)) (C_d sigma^2 / R)^(1/3) (1 bar)^(-2/3) (600 K)^(4/3) with
    beta c_p = R / n_LW, R = R_gas / mu [J kg^-1 K^-1], L = planet radius; GJ 1132 b, N2, chi = 0.2: 1.9 """
    R = R_GAS / (mu * 1e-3)
    return ((n_lw * radius_m * g_si / (chi * R)) * (C_d * SIGMA_SI ** 2 / R) ** (1 / 3) * 1e5 ** (-2 / 3)
            * 600.0 ** (4 / 3))


def planck_ratio(lam_um, T1, T0):
    """ B_lambda(T1) / B_lambda(T0) at wavelengths lam_um [um], temperatures T1, T0 [K] """
    x = H_CGS * C_CGS / (np.asarray(lam_um) * 1e-4 * K_B_CGS)
    return np.expm1(x / T0) / np.expm1(x / T1)


class PlanckGrid:
    """Precompute the wavelength-dependent factors of B_lambda per micron."""

    def __init__(self, lam_um):
        lam = lam_um * 1e-4
        self.factor = 2 * H_CGS * C_CGS ** 2 / lam ** 5 * 1e-4
        self.exponent = H_CGS * C_CGS / (lam * K_B_CGS)

    def __call__(self, temperature):
        with np.errstate(over="ignore"):
            return self.factor / np.expm1(self.exponent / temperature)


def _planck_um(lam_um, T):
    """ B_lambda [erg s^-1 cm^-2 sr^-1 per micron] at wavelengths lam_um [um] and temperature T [K] """
    return PlanckGrid(lam_um)(T)


def read_star_flux(path, dataset):
    """ returns a stellar spectrum of a HELIOS star file (path relative to HELIOS_DIR or absolute) """
    with h5py.File(os.path.join(HELIOS_DIR, path) if not os.path.isabs(path) else path, "r") as f:
        return np.asarray(f[dataset][:], float)


@lru_cache(maxsize=MAX_STELLAR_GRIDS)
def _read_stellar_grid(version, dataset, factor):
    """ loads an immutable array on the stellar file's wavelength grid """
    values = read_star_flux(version[0], dataset)
    values *= factor
    values.setflags(write=False)
    return values


def get_stellar_grid(path, dataset, factor=1.):
    """ shares stellar data across compatible engines until the input file changes """
    version = get_file_version(os.path.join(HELIOS_DIR, path))
    return _read_stellar_grid(version, dataset, factor)
