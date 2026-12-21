""" thermal emission, reflected light and Bond albedo """
import numpy as np

from .constants import SIGMA_CGS
from .radiation import planck_ratio


class Emission:
    """ thermal emission, reflected light and Bond albedo """

    def calculate_bond_albedo(self, result):
        """ returns the Bond albedo of a dayside Result (HELIOS passes with and without starlight) """
        with self.gpu:
            return self.helios.calculate_bond_albedo(result)

    def calculate_emission_spectrum(self, theta, result):
        """ returns lam [um], dlam [um], F_up at the TOA and F_* at the stellar surface [erg s^-1 cm^-3] of a dayside
        Result """
        if self.emission == "post":
            spectrum = self.helios.post_process(result, **self.post_options)
            lam, dlam, F_planet, F_star = spectrum.lam, spectrum.dlam, spectrum.F_up_toa, self.F_star_post
            if spectrum.wavelength_bins is not None:                 # a wavelength range: the star at its bins
                F_star = F_star[spectrum.wavelength_bins[0]:spectrum.wavelength_bins[1]]
        else:
            lam, dlam, F_planet, F_star = result.lam, result.dlam, result.F_up_toa, self.F_star_iter
        if len(F_star) != len(lam):
            raise ValueError("star dataset has {} points, the {} grid {}".format(len(F_star), self.emission, len(lam)))
        # the stellar flux: scaled bolometrically, and to T_eff
        if self.star_factor is None:
            self.star_factor = 1.0 if self.star_scaling == "none" else \
                SIGMA_CGS * self.T_star ** 4 / np.sum(self.F_star_iter * result.dlam * 1e-4)
        F_star = F_star * self.star_factor
        T_eff = self.get_parameter(theta, "T_eff")
        if T_eff != self.T_star:
            F_star = F_star * planck_ratio(lam, T_eff, self.T_star)
        return lam, dlam, F_planet, F_star
