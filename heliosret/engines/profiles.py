""" temperature and composition profiles on the spectral grid """
import numpy as np

from .resources import COLUMN_OPTIONS


# No convective adjustment takes place in a prescribed column.
PRESCRIBED_KAPPA = 2. / 7.       # R / c_p for an ideal diatomic gas
PROFILE_LAYERS_PER_DECADE = 10.5  # default sampling per decade of pressure


class PrescribedProfiles:
    """ temperature and composition profiles on the spectral grid """

    def make_temperature_function(self, theta, run_options, profile=None, suffix=""):
        """ returns T(p [bar]) [K] of a prescribed profile (profile: default the dayside profile; parameters
        <name><suffix>), or None for invalid parameters """
        import helios_transmission as ht
        profile = self.profile if profile is None else profile
        kind = profile["type"]

        def get_value(name, default=None):
            return float(theta.get(name + suffix, self.fixed.get(name + suffix, default)))

        if kind == "isothermal":
            T = get_value("T_iso")
            return lambda p: np.full(np.shape(p), T)
        if kind == "madhusudhan_seager":
            P1, P3 = 10 ** get_value("log_P1"), 10 ** get_value("log_P3")
            if not P1 < P3:
                return None
            P0 = profile.get("P0_bar") or float(run_options.get("toa_pressure", self.toa_default)) * 1e-6
            arguments = (get_value("T0"), P1, get_value("alpha1"), get_value("alpha2"), P3, get_value("T3"))
            return lambda p: ht.madhusudhan_seager(p, *arguments, P0=P0)
        log_gamma2 = theta.get("log_gamma2" + suffix, self.fixed.get("log_gamma2" + suffix))
        gravity = float(run_options.get("surface_gravity", self.settings["surface_gravity"]))
        arguments = (get_value("T_int"), get_value("beta") * self.get_parameter(theta, "T_eq0"),
                     10 ** get_value("log_k_th"), 10 ** get_value("log_gamma"), gravity)
        return lambda p: ht.line2013(p, *arguments, gamma2=None if log_gamma2 is None else 10 ** float(log_gamma2),
                                     alpha=get_value("alpha", 0.0))

    def make_prescribed_atmosphere(self, theta, run_options, profile=None, suffix="", emission=True):
        """ returns the atmosphere of a prescribed profile (as make_temperature_function) with the fields of a HELIOS
        Result that the spectra use (the TOA spectrum of a post-processing pass on the iterative set if there is eclipse
        data and emission), or None if invalid """
        temperature_function = self.make_temperature_function(theta, run_options, profile, suffix)
        if temperature_function is None:
            return None
        composition = {k: run_options[k] for k in ("vmr", "partial_pressures") if k in run_options}
        options = {k: v for k, v in run_options.items() if k not in ("vmr", "partial_pressures")}
        # A shared opacity backend must never supply another planet's geometry.
        if getattr(self, "_backend", None) is not None and self._backend.key is not None:
            for name in COLUMN_OPTIONS:
                options.setdefault(name, self.settings[name])
        if "chemistry" in options:
            from ..chemistry.equilibrium import prescribed_profiles
            chemistry = options.pop("chemistry")
            # A prescribed spectral pass has no convective solver.
            options["kappa_value"] = PRESCRIBED_KAPPA
            p0 = options["boa_pressure"] * 1e-6
            p_top = options["toa_pressure"] * 1e-6
            levels = int(options.get("number_of_layers", np.ceil(PROFILE_LAYERS_PER_DECADE * np.log10(p0 / p_top))))
            pressures = np.geomspace(p0, p_top, 2 * levels + 1)
            temperatures = temperature_function(pressures)
            if not np.all(np.isfinite(temperatures) & (temperatures > 0)):
                return None
            overrides = {g: 10. ** self.get_parameter(theta, "log_x_" + g) for g in self.equilibrium["free_gases"]}
            if sum(overrides.values()) >= 1:
                return None
            profiles = prescribed_profiles(self.gases, chemistry, temperatures, pressures, overrides)
            composition = dict(profiles=(pressures, profiles))

        # Reject invalid sampled temperatures while letting setup errors reach the caller.
        def calculate_temperature(pressure_bar):
            temperature = temperature_function(pressure_bar)
            if not np.all(np.isfinite(temperature) & (temperature > 0)):
                raise FloatingPointError("invalid temperature in prescribed profile")
            return temperature

        try:
            atmosphere = self.helios.prescribe(calculate_temperature, **composition, **options)
        except FloatingPointError:
            return None
        if "profiles" in composition:
            atmosphere.vmr_pressure, atmosphere.vmr = composition["profiles"]
        f = float(self.profile["f"])
        atmosphere.f_factor, atmosphere.p_surface = f, float(atmosphere.p_lay[0])
        atmosphere.gravity = float(run_options.get("surface_gravity", self.settings["surface_gravity"]))
        toa_bar = float(run_options.get("toa_pressure", self.toa_default)) * 1e-6
        atmosphere.p_int = np.array([atmosphere.p_lay[0], toa_bar])
        if emission and self.eclipse is not None:
            spectrum = self.helios.emission(atmosphere, opacities="iterative")
            atmosphere.lam, atmosphere.dlam, atmosphere.F_up_toa = spectrum.lam, spectrum.dlam, spectrum.F_up_toa
        return atmosphere
