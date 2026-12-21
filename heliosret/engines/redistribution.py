""" relates dayside heat transport to planetary properties and the limb temperature """
import numpy as np

from ..chemistry.heat_capacity import R_GAS
from .constants import SIGMA_SI


KOLL_C_D, KOLL_N_LW = 1.9e-3, 2.0        # Koll (2022): drag coefficient, pressure-broadened lines
F_DAYSIDE = 2.0 / 3.0                     # redistribution factor of a dayside without heat transport
CHI_DEFAULT = 0.2                         # Koll's heat-engine efficiency without log_chi in theta or fixed
K_F_DEFAULT = 2.0                         # k of Koll's f formula without log_k_f or HELIOS settings (HELIOS's default)


def koll_epsilon(f):
    """ redistribution efficiency eps of f = 2/3 - 5/12 eps (Cowan & Agol 2011; Koll 2022) """
    return float(np.clip((F_DAYSIDE - f) * 12.0 / 5.0, 0.0, 1.0))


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
