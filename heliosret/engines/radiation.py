""" computes monochromatic blackbody radiance and flux ratios """
import numpy as np

from .constants import C_CGS, H_CGS, K_B_CGS


def planck_ratio(lam_um, T1, T0):
    """ B_lambda(T1) / B_lambda(T0) at wavelengths lam_um [um], temperatures T1, T0 [K] """
    x = H_CGS * C_CGS / (np.asarray(lam_um) * 1e-4 * K_B_CGS)
    return np.expm1(x / T0) / np.expm1(x / T1)


class PlanckGrid:
    """ stores the wavelength-dependent factors of B_lambda per micron """

    def __init__(self, lam_um):
        lam = lam_um * 1e-4
        self.factor = 2 * H_CGS * C_CGS ** 2 / lam ** 5 * 1e-4
        self.exponent = H_CGS * C_CGS / (lam * K_B_CGS)

    def __call__(self, temperature):
        with np.errstate(over="ignore"):
            return self.factor / np.expm1(self.exponent / temperature)


def calculate_planck_radiance(lam_um, T):
    """ returns B_lambda [erg s^-1 cm^-2 sr^-1 per micron] at wavelengths lam_um [um] and temperature T [K] """
    return PlanckGrid(lam_um)(T)
