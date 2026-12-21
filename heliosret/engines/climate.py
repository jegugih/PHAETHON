""" hydrostatic parameters, chemistry and radiative-convective equilibrium """
import numpy as np

from ..chemistry import heat_capacity, species
from ..parameters.composition import X_MIN, clr_fractions, composition_columns
from ..parameters.resolution import calculate_orbit
from ..parameters.surface import get_surface_value
from .constants import AU_M, G_CGS, M_EARTH_G, R_JUP_M
from .redistribution import CHI_DEFAULT, K_F_DEFAULT, koll_k
from .warm_start import convert_run_options_to_vector


class ClimateColumn:
    """ hydrostatic parameters, chemistry and radiative-convective equilibrium """

    def get_parameter(self, theta, name):
        """ returns a parameter: from theta, fixed, then the HELIOS settings (T_eq0 from a_Rs and T_eff if given) """
        if name in ("A_sw", "A_s"):
            albedo = get_surface_value(theta, self.fixed, name)
            return float(self.settings.get("surface_albedo", 0.) if albedo is None else albedo)
        if name in theta:
            return float(theta[name])
        if name in self.fixed:
            return float(self.fixed[name])
        if name == "log_k_f":
            return float(np.log10(self.settings.get("f_approximation_constant_k", K_F_DEFAULT)))
        if name == "log_chi":
            return float(np.log10(CHI_DEFAULT))
        if name == "T_eq0":
            if "a_Rs" in theta or "a_Rs" in self.fixed:
                return calculate_orbit(name, self.get_parameter(theta, "T_eff"), self.get_parameter(theta, "a_Rs"))
            return self.T_star * np.sqrt(self.R_star / (2 * float(self.settings["orbital_distance"]) * AU_M))
        if name == "T_eff":
            return self.T_star
        if name == "Rp_Rs":
            return float(self.settings["radius_planet"]) * R_JUP_M / self.R_star
        if name == "T_scale":
            return 1.0
        raise KeyError(name)

    def calculate_gravity(self, theta):
        """ returns the surface gravity [cm s^-2]: G M_p / R_p^2 of the planet mass M_p [M_Earth] at R_p = Rp_Rs R_*, or
        the HELIOS setting without M_p """
        if "M_p" in theta or "M_p" in self.fixed:
            radius_cm = self.get_parameter(theta, "Rp_Rs") * self.R_star * 1e2
            return G_CGS * self.get_parameter(theta, "M_p") * M_EARTH_G / radius_cm ** 2
        return float(self.settings["surface_gravity"])

    def calculate_clr_mixing_ratios(self, theta):
        """Return gas fractions above the numerical floor or reject an excluded composition."""
        x, accepted = clr_fractions(self.gases, {**self.fixed, **theta}, self.clr_x_min)
        return {g: float(v) for g, v in zip(self.gases, x) if v > X_MIN} if accepted else None

    def _composition(self, theta):
        x, total, valid, partial = composition_columns(
            self.gases, self.composition, {**self.fixed, **theta}, self.fill, self.clr_x_min)
        if not valid:
            return None, None, None
        if self.composition in ("dirichlet", "clr"):
            x = {g: float(v) for g, v in x.items() if v > X_MIN}
            norm = sum(x.values())
            x = {g: v / norm for g, v in x.items()}
        return x, total, partial

    def calculate_mixing_ratios(self, theta):
        """Return gas fractions and pressure in bar without running HELIOS or writing a kappa file."""
        if self.composition == "equilibrium":
            raise ValueError("equilibrium abundances depend on pressure and temperature, request a kept model")
        return self._composition(theta)[:2]

    def make_kappa_options(self, x):
        """ returns the HELIOS options of R / c_p for the mixing ratios {gas: x}: a number, or the kappa file, which
        is written here """
        x = {g: v for g, v in x.items() if v > 0}
        if self.kappa == "temperature":
            heat_capacity.write_kappa_file(self.kappa_path, x)
            return dict(kappa_value="file", kappa_file_path=self.kappa_path)
        if self.kappa == "constant":
            return dict(kappa_value=1.0 / sum(v / heat_capacity.KAPPA[g] for g, v in x.items()))
        return dict(kappa_value=float(self.kappa))

    def make_run_options(self, theta):
        """ returns the HELIOS run arguments, or None for an invalid composition (writes the kappa file of kappa
        "temperature") """
        if self.composition == "equilibrium":
            from ..chemistry.equilibrium import equilibrium_options
            total = 10. ** self.get_parameter(theta, "log_p_surf")
            chemistry = equilibrium_options(self.equilibrium, {**self.fixed, **theta})
            run_options = dict(chemistry=chemistry, boa_pressure=total * 1e6, kappa_value=self.kappa)
        else:
            x, total, partial = self._composition(theta)
            if x is None:
                return None
            if partial is not None:
                run_options = dict(partial_pressures=partial)
            else:
                vmr = dict(x)
                if self.composition == "vmr" and isinstance(self.fill, str):
                    vmr[self.fill] = "fill"
                run_options = dict(vmr=vmr, boa_pressure=total * 1e6)
            run_options.update(self.make_kappa_options(x))
        # orbital distance a [AU], k of Koll's f formula, kappa, top of the atmosphere and number of layers
        a = self.R_star / 2 * (self.T_star / self.get_parameter(theta, "T_eq0")) ** 2 / AU_M
        gravity = self.calculate_gravity(theta)
        if "M_p" in theta or "M_p" in self.fixed:
            run_options["surface_gravity"] = gravity
        if "f_factor" in theta or "f_factor" in self.fixed:
            f = self.get_parameter(theta, "f_factor")
            if not 0 < f <= 1:
                if "f_factor" in theta:
                    return None
                raise ValueError("f_factor must be in (0, 1]")
            run_options.update(f_factor=f, use_f_approximation_formula="no", direct_irradiation_beam="no")
            k = K_F_DEFAULT
        elif self.composition == "equilibrium":
            k = K_F_DEFAULT
        elif "log_chi" in theta or "log_chi" in self.fixed:
            mu = sum(v * species.get_mass(g) for g, v in x.items())
            k = koll_k(10 ** self.get_parameter(theta, "log_chi"), mu, gravity * 1e-2,
                       self.get_parameter(theta, "Rp_Rs") * self.R_star)
        else:
            k = 10 ** self.get_parameter(theta, "log_k_f")
        toa = min(self.toa_default, total * 1e6 * self.toa_ratio)
        if "log_p_ref" in theta or "log_p_ref" in self.fixed:
            # HELIOS anchors the hydrostatic radius and gravity at this pressure.
            # Reject out-of-column levels here, before the HELIOS reader exits.
            if self.settings.get("planet_type") != "gas":
                raise ValueError("log_p_ref requires planet_type='gas'")
            log_ref = self.get_parameter(theta, "log_p_ref")
            if not np.log10(toa * 1.e-6) <= log_ref <= np.log10(total):
                return None
            run_options["reference_pressure"] = 10. ** log_ref * 1.e6
        run_options.update(surface_albedo=self.get_parameter(theta, "A_sw"), f_approximation_constant_k=k,
                           orbital_distance=a, toa_pressure=toa)
        if self.layers_per_decade is not None:
            run_options["number_of_layers"] = max(int(self.min_layers),
                                                  int(np.ceil(self.layers_per_decade * np.log10(total * 1e6 / toa))))
        return run_options

    def calculate_dayside(self, theta, run_options):
        """ returns the prescribed column or solves for equilibrium from a nearby profile """
        if self.profile["type"] != "rce":
            return self.make_prescribed_atmosphere(theta, run_options)

        # Keep the initial profile and the convergence history local to this planet.
        inputs = None if self.warm_starts is None else convert_run_options_to_vector(run_options, self.gases)
        start = None if inputs is None else self.warm_starts.find_start(inputs)
        result = self.helios.run(start=start, **run_options)
        if inputs is not None:
            self.warm_starts.record_run(inputs, result)
        return result
