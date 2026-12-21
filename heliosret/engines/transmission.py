""" limb temperatures, aerosol sectors and transit spectra """
import traceback

import numpy as np

from ..parameters.composition import COVERAGE_SECTORS, convert_fractions_to_mixing_ratios
from ..parameters.definitions import AEROSOL_PARAMETERS, PROFILE_TYPES, COUPLED_LIMBS
from .constants import R_JUP_M
from .errors import ModelFailure, NUMERICAL_ERRORS
from .redistribution import calculate_temperature_scale


AEROSOLS = tuple(AEROSOL_PARAMETERS)
SUB_SHELLS = 4                            # transmission: sub-shells per half layer (default)
TOP_PRESSURE_BAR = 1e-11                  # transmission: isothermal extension up to this pressure [bar] (default)
TRANSIT_RANGE_MARGIN = 1.02               # transmission: the transit data's range widened by this factor (default)


class Transmission:
    """ limb temperatures, aerosol sectors and transit spectra """

    def _check_limb(self, settings):
        """ checks the limb temperature of the transmission settings; a decoupled limb profile goes to self.limb """
        temperature = settings["temperature"]
        if isinstance(temperature, dict):
            if temperature.get("type") not in PROFILE_TYPES:
                raise ValueError("a decoupled limb profile needs type {}".format(" | ".join(PROFILE_TYPES)))
            self.limb = dict(temperature)
            return
        if self.composition == "equilibrium" and temperature != "dayside":
            raise ValueError("equilibrium transmission requires the unscaled column or a prescribed limb")
        if not (temperature in COUPLED_LIMBS or isinstance(temperature, (int, float))):
            raise ValueError("transmission temperature must be one of {}, a number or dict(type=...)".format(
                COUPLED_LIMBS))
        if temperature in ("terminator", "global") and self.profile["type"] != "rce":
            raise ValueError("transmission temperature '{}' scales the RCE dayside with Koll's f: with a prescribed "
                             "dayside use dayside, free, a number or a decoupled limb profile".format(temperature))

    def get_transmission_set(self, transmission):
        """ returns the post-processing set of the transmission (opacity_dir, star_dataset, star_file) """
        return {k: transmission[k] for k in ("opacity_dir", "star_dataset", "star_file") if transmission.get(k)}

    def _set_up_transmission(self, settings):
        """ completes the transmission settings with their defaults and sets up the transmission """
        import helios_transmission
        self.ht = helios_transmission
        settings.setdefault("temperature", "dayside")
        settings.setdefault("sub_shells", SUB_SHELLS)
        settings.setdefault("refraction", True)
        settings.setdefault("forward_scattering", True)
        settings.setdefault("limb_darkening", (0.0, 0.0))
        settings.setdefault("device", "gpu")
        settings.setdefault("aerosols", None)
        if settings["aerosols"] not in (None,) + AEROSOLS:
            raise ValueError("transmission aerosols must be None or one of {}".format(AEROSOLS))
        if settings.get("top_decades") is None:
            settings.setdefault("top_pressure_bar", TOP_PRESSURE_BAR)
        self._check_limb(settings)
        self.trans_range = settings.get("wavelength_um") or (self.transit.range_um[0] / TRANSIT_RANGE_MARGIN,
                                                             self.transit.range_um[1] * TRANSIT_RANGE_MARGIN)
        self.lam_t = self.dlam_t = self.F_star_t = None
        self.trans = settings

    def calculate_limb_scale(self, theta, f):
        """ returns s of the coupled limb mode at the redistribution factor f (T_scale from theta, fixed, then 1) """
        return calculate_temperature_scale({"T_scale": self.get_parameter(theta, "T_scale")}, self.trans["temperature"],
                                           f)

    def make_limb_atmosphere(self, theta, dayside, run_options):
        """ returns the atmosphere of the limbs and its temperature scale s: the dayside atmosphere with s of the
        coupled mode, or the decoupled limb profile with s = 1 (None if invalid) """
        if self.limb is None:
            return dayside, self.calculate_limb_scale(theta, dayside.f_factor)
        return self.make_prescribed_atmosphere(theta, run_options, self.limb, "_limb", emission=False), 1.0

    def make_aerosol_sectors(self, theta):
        """ returns the aerosol sectors of the limbs (helios_transmission.check_aerosol_sectors), None if clear """
        model = self.trans["aerosols"]
        if model is None:
            return None
        deck_bar = None if model == "haze" else 10 ** self.get_parameter(theta, "log_p_cloud")
        haze = (None if model in ("cloud", "partial_cloud")
                else (10 ** self.get_parameter(theta, "log_haze"), self.get_parameter(theta, "haze_slope")))
        if model in ("cloud", "haze", "cloud_haze"):
            return [dict(fraction=1.0, deck_bar=deck_bar, haze=haze)]
        if model == "partial_cloud":
            f_cloud = self.get_parameter(theta, "f_cloud")
            return [dict(fraction=f_cloud, deck_bar=deck_bar), dict(fraction=1.0 - f_cloud)]
        # partial: cloud only, haze only, both, clear (COVERAGE_SECTORS)
        fractions = convert_fractions_to_mixing_ratios([self.get_parameter(theta, "cover_{}".format(k))
                                                        for k in range(1, len(COVERAGE_SECTORS))])
        return [dict(fraction=fractions[0], deck_bar=deck_bar), dict(fraction=fractions[1], haze=haze),
                dict(fraction=fractions[2], deck_bar=deck_bar, haze=haze), dict(fraction=fractions[3])]

    def calculate_transit_spectrum(self, theta, result, scale=None):
        """ returns lam [um], dlam [um], the transit depth and the temperature scale s on the opacity-sampling grid
        through the atmosphere result, its temperatures times s (default: of the coupled mode) """
        if scale is None:
            scale = self.calculate_limb_scale(theta, result.f_factor)
        top = (self.trans["top_pressure_bar"] if self.trans.get("top_decades") is None
               else result.p_surface * 10.0 ** -float(self.trans["top_decades"]))
        extension = max(0.0, float(np.log10(float(np.min(result.p_int)) / top)))
        # in pycuda's context until the pass's GPU arrays are freed: a block returned to the memory pool after
        # HELIOS emptied it (_trim_pool) needs a current context, or pycuda aborts the process
        with self.gpu:
            try:
                transmission = self.ht.calculate_transit_spectrum(
                    self.helios, result, lam_range_um=self.trans_range, sub_shells=self.trans["sub_shells"],
                    top_decades=extension, refraction=self.trans["refraction"], T_scale=scale,
                    forward_scattering=self.trans["forward_scattering"], limb_darkening=self.trans["limb_darkening"],
                    device=self.trans["device"], aerosol_sectors=self.make_aerosol_sectors(theta),
                    radius_planet=self.get_parameter(theta, "Rp_Rs") * self.R_star / R_JUP_M)
            except Exception as error:
                traceback.clear_frames(error.__traceback__)         # their GPU arrays are freed here
                if isinstance(error, NUMERICAL_ERRORS):
                    raise ModelFailure("HELIOS transmission failed: " + str(error)) from error
                raise
        self.lam_t, self.dlam_t, self.F_star_t = transmission.lam, transmission.dlam, transmission.F_star
        return transmission.lam, transmission.dlam, transmission.depth, scale
