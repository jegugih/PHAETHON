""" Transit light source effect (Rackham et al. 2018): unocculted spots and faculae on band transit depths.
A light curve measures the blocked photospheric flux over the disk-integrated flux, so in a band
depth_band = <depth>_band eps_band, eps_band = S_phot / ((1 - f_spot - f_fac) S_phot + f_spot S_spot + f_fac S_fac),
<depth>_band the depth averaged with the photosphere (Dataset.calculate_transit_depths), S_x the band integrals of the
stellar spectra at T_phot, T_spot, T_fac with the band weights (Dataset.calculate_weight_matrix: throughput x lambda x
dlambda) on the models' own wavelengths: integrated first, the ratio formed afterwards. f_spot, f_fac: covering
fractions of the unocculted disk. Spectra: a star_tool/contamination_table.py table (one model family; linear in log10
Teff (SPHINX) or Teff (PHOENIX) between its nodes, renormalized to the bolometric flux of a Teff blackbody over the
model wavelengths if the table says so, as sphinx_interp). """
import numpy as np
import h5py

H_CGS, C_CGS, K_B_CGS = 6.62607015e-27, 2.99792458e10, 1.380649e-16
NODE_TOLERANCE = 1e-12          # the table's temperature range, widened by this (in its interpolation variable)


def planck_flux(T, lam_um):
    """ pi B_lambda [erg s^-1 cm^-2 cm^-1] at temperature T [K] and wavelengths lam_um [um] """
    lam = np.asarray(lam_um, float) * 1e-4
    return np.pi * 2 * H_CGS * C_CGS ** 2 / lam ** 5 / np.expm1(H_CGS * C_CGS / (lam * K_B_CGS * T))


class StellarContamination:
    """ stellar spectra of a contamination table and, with a dataset, their band integrals """

    def __init__(self, path, dataset=None):
        with h5py.File(path, "r") as f:
            self.teff = f["teff"][:]
            self.spectra = f["spectra"][:]
            self.lam, self.dlam = f["wavelengths_um"][:], f["dlam_um"][:]
            self.bolometric = f["bolometric"][:]
            self.attrs = dict(f.attrs)
        self.log_teff = self.attrs["interpolation"] == "log10_teff"
        self.renormalize = bool(self.attrs["renormalize"])
        self.nodes = np.log10(self.teff) if self.log_teff else self.teff
        # band integrals of the node spectra (bands, nodes)
        self.band_integrals = (None if dataset is None
                               else dataset.calculate_weight_matrix(self.lam, self.dlam) @ self.spectra.T)
        self.path = path

    def _calculate_node_weights(self, T):
        """ returns the node index i, the weight of node i + 1 and the renormalization factor of the spectrum at
        T [K] """
        x = np.log10(T) if self.log_teff else float(T)
        if not self.nodes[0] - NODE_TOLERANCE <= x <= self.nodes[-1] + NODE_TOLERANCE:
            raise ValueError("T = {:.0f} K outside the table {:.0f}-{:.0f} K ({})".format(
                T, self.teff[0], self.teff[-1], self.path))
        i = int(np.clip(np.searchsorted(self.nodes, x) - 1, 0, len(self.nodes) - 2))
        weight = (x - self.nodes[i]) / (self.nodes[i + 1] - self.nodes[i])
        factor = 1.0
        if self.renormalize:
            factor = (np.sum(planck_flux(T, self.lam) * self.dlam * 1e-4)
                      / ((1 - weight) * self.bolometric[i] + weight * self.bolometric[i + 1]))
        return i, weight, factor

    def calculate_spectrum(self, T):
        """ returns the stellar spectrum at T [K] on the table wavelengths [erg s^-1 cm^-2 cm^-1] """
        i, weight, factor = self._calculate_node_weights(T)
        return factor * ((1 - weight) * self.spectra[i] + weight * self.spectra[i + 1])

    def calculate_band_flux(self, T):
        """ returns the band integrals of the stellar spectrum at T [K] """
        i, weight, factor = self._calculate_node_weights(T)
        return factor * ((1 - weight) * self.band_integrals[:, i] + weight * self.band_integrals[:, i + 1])

    def calculate_depth_factor(self, T_phot, f_spot=0.0, T_spot=None, f_fac=0.0, T_fac=None):
        """ returns eps per band, the factor on the transit depths (temperatures in K) """
        S_phot = self.calculate_band_flux(T_phot)
        mean = (1.0 - f_spot - f_fac) * S_phot
        if f_spot:
            mean = mean + f_spot * self.calculate_band_flux(T_spot)
        if f_fac:
            mean = mean + f_fac * self.calculate_band_flux(T_fac)
        return S_phot / mean
