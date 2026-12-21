"""Returned spectra and climate diagnostics for any forward model."""
import numpy as np


class Model:
    """ the outputs of one forward-model call, as attributes: the band depths eclipse and transit [ppm], T_surface [K],
    p_surface [bar], f, converged, residual, runtime [s]. For compatibility, converged accepts a successful
    prescribed forward model. climate_status records "not_run", "converged" or "failed". Only a solved climate
    has a measured residual. Kept on request are eclipse_spectrum and transit_spectrum
    (wavelength [um], depth [ppm]), the HELIOS Result of the dayside (result) and the atmosphere of the limbs (limb) """

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def _get_profile(self, name):
        """ returns a per-layer field of the kept dayside atmosphere (the limbs' without a dayside run), or None """
        atmosphere = getattr(self, "result", None) or getattr(self, "limb", None)
        return None if atmosphere is None else getattr(atmosphere, name, None)

    @property
    def pressure(self):
        """ layer pressures [bar], bottom up """
        return self._get_profile("p_lay")

    @property
    def temperature(self):
        """ layer temperatures [K], bottom up """
        return self._get_profile("T_lay")

    @property
    def convective(self):
        """ HELIOS's convective mark of each layer, bottom up (HELIOS's own list ends with the surface's) """
        marks = self._get_profile("convective")
        return None if marks is None else np.asarray(marks)[:len(self.pressure)]
