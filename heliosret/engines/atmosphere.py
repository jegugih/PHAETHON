""" coordinates a dayside column, emission and transmission for one planet """
import json
import os
import sys
import tempfile
import time

from ..chemistry import heat_capacity, species
from ..io.paths import HELIOS_DIR
from ..io.stellar import get_stellar_grid
from ..parameters.composition import CLR_X_MIN
from ..parameters.definitions import COMPOSITIONS, PROFILE_TYPES
from .climate import ClimateColumn
from .constants import R_SUN_M
from .emission import Emission
from .gpu import InContext, make_own_context, share_primary_context
from .prediction import Model
from .profiles import PrescribedProfiles
from .redistribution import F_DAYSIDE
from .resources import TransmissionBackend, make_backend_key
from .transmission import Transmission
from .warm_start import WarmStarts


class Forward(ClimateColumn, PrescribedProfiles, Emission, Transmission):
    """ HELIOS dayside column and limb transmission of the parameters theta: Forward(theta) returns a Model """

    def __init__(self, param_file, gases, opacity_dir, star, helios, eclipse=None, transit=None, emission="iterative",
                 post=None, post_options=None, transmission=None, contamination=None, composition="partial_pressures",
                 fill=None, clr_x_min=CLR_X_MIN, profile=None,
                 fixed=None, cia=None, kappa="temperature", toa_ratio=1e-7, layers_per_decade=None, min_layers=0,
                 scattering=None,
                 star_scaling="bolometric", gpu_context="own", warm_start=True, jacobian_chunk=None, quiet=True, equilibrium=None,
                 *, transmission_backend=None):
        """
        gases:        HELIOS gas names; CIA pairs of them are added (cia: HELIOS CIA names instead)
        star:         (file, dataset) on the grid of opacity_dir
        helios:       HELIOS options for every run (planet parameters: radius_planet [R_Jup], radius_star [R_Sun],
                      temperature_star, orbital_distance [AU], surface_gravity [cgs]; solver settings)
        eclipse, transit: Dataset
        emission:     "iterative" (TOA flux of the iterative run) or "post" (post-processing pass, needs post)
        post:         dict(opacity_dir, star_dataset[, star_file]) for emission "post"
        post_options: HELIOS options of the post-processing pass (e.g. wavelength_range=(lower, upper) [um])
        transmission: dict of HELIOS-EOS helios_transmission on the instance's post-processing set, which this dict
                      gives: opacity_dir of an opacity-sampling set (e.g. a ktable/subset_wavelengths.py subset),
                      star_dataset, star_file (without them: the set of post, shared with emission "post");
                      temperature: the limb T-P profile (below), sub_shells=4,
                      refraction=True, forward_scattering=True, limb_darkening=(u1, u2), device="gpu" (chord sums;
                      or "cpu"), post_only (prescribed transit alone, skip loading iterative tables), wavelength_um (default: range of the transit data +- 2%), top_pressure_bar
                      (isothermal extension above the HELIOS TOA up to this pressure; default 1e-11) or top_decades
                      (this many decades above the surface); aerosols at the limbs (one optics pass for every sector):
                      None (clear), "cloud" (grey deck, log_p_cloud), "haze" (parametric haze, log_haze, haze_slope),
                      "cloud_haze" (both everywhere), "partial" (sectors with cloud only, haze only, both, and clear;
                      cover_1..3) or "partial_cloud" (the deck on f_cloud of the limbs, the rest clear)
        profile:      the dayside T-P profile: dict(type="rce") (default: HELIOS radiative-convective equilibrium), or a
                      prescribed profile without a temperature solution (HELIOS-EOS
                      helios_transmission.make_prescribed_atmosphere): "isothermal" (parameter T_iso),
                      "madhusudhan_seager" (T0, log_P1, alpha1, alpha2, log_P3, T3; P0_bar the top, default the model
                      top; P1 < P3), "line2013" (T_int, beta (T_eq = beta T_eq0), log_k_th
                      [cm^2 g^-1], log_gamma, optional log_gamma2 and alpha; gravity of the settings). The eclipse then
                      comes from one HELIOS post-processing pass on the iterative set (f: its redistribution factor for
                      the reflected light, default 2/3)
                      Limbs (transmission temperature):
                      coupled, T_limb(p) = s T_day(p) of the dayside profile: "dayside" (s = 1), "terminator"
                      (T_limb^4 = (T_day^4 + T_night^4) / 2 with Koll's f, RCE only), "global" (s = (1 / 4f)^1/4, RCE
                      only), "free" (s = T_scale), a number (s)
                      decoupled: dict(type="isothermal" | "madhusudhan_seager" | "line2013"[, P0_bar]), the
                      limbs' own profile with the parameters of a dayside profile of that type plus "_limb" (T_iso_limb,
                      ...). Without eclipse data no dayside model is run
        contamination: dict(table=<star_tool/contamination_table.py table>): unocculted spots and faculae on the
                      band transit depths (heliosret.observations.contamination); parameters f_spot, dT_spot, f_fac, dT_fac (spot and
                      facula temperatures T_eff + dT; absent: 0)
        kappa:        the adiabatic coefficient R / c_p of the dayside's convective layers (c_p the molar heat capacity
                      of the mixture, R the gas constant): "temperature" (c_p(T) of the NIST-JANAF tables,
                      heliosret.chemistry.heat_capacity, given to HELIOS as a kappa file), "constant" (the gases' values near
                      300 K, KAPPA; the runs before 2026-12-15) or a number
        toa_ratio:    the TOA pressure is at most this fraction of the BOA pressure
        layers_per_decade: number of layers = max(min_layers, ceil(this x log10(p_BOA / p_TOA))); default: HELIOS's
                      automatic 10.5
        star_scaling: "bolometric": F_* of the eclipse depths scaled as the irradiation of the iterative run (HELIOS
                      energy budget correction: int F_* dlambda = sigma T_star^4 on the iterative grid); "none"
        gpu_context:  "own": pycuda in its own CUDA context, current only during HELIOS calls (self.helios is a proxy
                      that pushes it), other CUDA libraries in the process on the primary context; "primary": all
                      share the primary context (heliosret.engines.gpu); one choice per process
        warm_start:   start each RCE dayside run from the converged profile of the earlier run nearest in the HELIOS
                      inputs (heliosret.engines.warm_start; default True, or a dict of WarmStarts settings; False: every run
                      cold).
                      The eclipse depths then depend on the earlier calls, within the convergence criterion (< 0.02 ppm
                      for L 98-59 c)
        jacobian_chunk: profiles per launch of HELIOS's Newton Jacobian (Helios(jacobian_chunk=); default all n + 2,
                      e.g. 16 keeps less GPU memory between runs, 1-2% slower)
        """
        if HELIOS_DIR not in sys.path:
            sys.path.insert(0, HELIOS_DIR)
        if gpu_context not in ("own", "primary"):
            raise ValueError("gpu_context must be 'own' or 'primary'")
        # the options
        if emission not in ("iterative", "post"):
            raise ValueError("emission must be 'iterative' or 'post'")
        if emission == "post" and post is None:
            raise ValueError("emission 'post' needs post=dict(opacity_dir, star_dataset)")
        if composition not in COMPOSITIONS:
            raise ValueError(f"composition must be one of {COMPOSITIONS}")
        self.equilibrium = equilibrium
        if composition == "equilibrium":
            if fill is not None or kappa == "constant":
                raise ValueError("FastChem supplies the background and needs a numeric or chemistry adiabat")
            from ..chemistry.equilibrium import chemistry_settings
            self.equilibrium = chemistry_settings(equilibrium or {}, gases, (profile or {}).get("type", "rce"))
            if kappa == "temperature":
                kappa = "chemistry"
        if composition == "vmr":
            from ..parameters.composition import fill_fractions
            fill_fractions(gases, fill)
        self.gases, self.composition, self.fill, self.clr_x_min = list(gases), composition, fill, float(clr_x_min)
        self.eclipse, self.transit, self.emission = eclipse, transit, emission
        self.fixed = dict(fixed or {})
        self.kappa, self.toa_ratio = kappa, toa_ratio
        self.layers_per_decade, self.min_layers = layers_per_decade, min_layers
        if star_scaling not in ("bolometric", "none"):
            raise ValueError("star_scaling must be 'bolometric' or 'none'")
        self.star_scaling, self.star_factor = star_scaling, None
        if not (kappa in ("temperature", "constant") or isinstance(kappa, (int, float))
                or (composition == "equilibrium" and kappa in ("chemistry", "chemistry_equilibrium", "chemistry_ledoux"))):
            raise ValueError("kappa must be 'temperature', 'constant' or a number")
        # Constant and chemistry-derived heat capacities need no temperature table.
        if kappa in ("temperature", "constant"):
            known = heat_capacity.list_gases() if kappa == "temperature" else heat_capacity.KAPPA
            missing = [gas for gas in self.gases if gas not in known]
            if missing:
                raise ValueError(f"no heat capacity for {missing}: give kappa as a number")
        self.settings = dict(planet="manual", planet_type="rocky")
        self.settings.update(helios)
        missing = [k for k in ("radius_planet", "radius_star", "temperature_star", "orbital_distance",
                               "surface_gravity") if k not in self.settings]
        if missing:
            raise ValueError("helios settings need {}".format(missing))
        self.R_star = float(self.settings["radius_star"]) * R_SUN_M
        self.T_star = float(self.settings["temperature_star"])
        self.toa_default = float(self.settings.pop("toa_pressure", 1.0))

        # the post-processing set: of emission "post", or of the transmission
        opacity_dir = os.path.join(os.path.abspath(os.path.expanduser(opacity_dir)), "")
        self.cia = species.find_cia_pairs(self.gases, opacity_dir, "kdistr") if cia is None else list(cia)
        post_set = None
        if post is not None:
            post = dict(post)
            self.F_star_post = get_stellar_grid(post.get("star_file", star[0]), post["star_dataset"])
            post_set = post
        if transit is not None:
            if transmission is None:
                raise ValueError("transit data need transmission=dict(opacity_dir, ...)")
            # the transmission runs on the post-processing set: its own, or the one of post
            transmission_set = self.get_transmission_set(transmission)
            if transmission_set:
                if post_set is not None:
                    raise ValueError("transmission and post give two post-processing sets: give one of them")
                post_set = transmission_set
            elif transmission_set is not None and post_set is None:
                raise ValueError("the transmission needs a post-processing set: give opacity_dir in transmission "
                                 "or post")
        self.post_options = dict(post_options or {})

        self.F_star_iter = get_stellar_grid(*star)

        # warm starts, the dayside profile, the transmission and the stellar contamination
        self.warm_starts = None
        if warm_start:
            self.warm_starts = WarmStarts(**(warm_start if isinstance(warm_start, dict) else {}))
        self.profile = dict(profile or {"type": "rce"})
        self.profile.setdefault("f", F_DAYSIDE)
        if self.profile["type"] not in ("rce",) + PROFILE_TYPES:
            raise ValueError("profile type must be rce, isothermal, madhusudhan_seager or line2013")
        self.contamination = None
        if contamination is not None:
            if transit is None:
                raise ValueError("contamination needs transit data")
            from ..observations.contamination import StellarContamination
            self.contamination = StellarContamination(contamination["table"], transit)

        if transmission and transmission.get("post_only"):
            if eclipse is not None or self.profile["type"] == "rce" or post_set is None:
                raise ValueError("post_only requires a prescribed HELIOS transmission model without eclipse data")
            # No iterative run. Select absorbers and Rayleigh species directly on the sampling grid.
            opacity_dir = None

        # Only the native, prescribed transit path has no iterative or external solver state.
        key = None
        if type(self) is Forward and eclipse is None and transit is not None and self.profile["type"] != "rce":
            key = make_backend_key(param_file, self.gases + self.cia, opacity_dir, star, post_set, self.settings,
                                   gpu_context=gpu_context, quiet=quiet, scattering=scattering,
                                   jacobian_chunk=jacobian_chunk)

        # pycuda.autoinit must be installed before importing HELIOS. Only a newly
        # created private context has an initial push for us to release.
        new_context = "pycuda.autoinit" not in sys.modules
        self.gpu = make_own_context() if gpu_context == "own" else share_primary_context()
        try:
            with self.gpu:
                from helios_api import Helios
                if not isinstance(transmission_backend, TransmissionBackend) or not transmission_backend.matches(key):
                    engine = Helios(param_file, self.gases + self.cia, opacity_dir, star, post=post_set,
                                    scattering=scattering, quiet=quiet, jacobian_chunk=jacobian_chunk, **self.settings)
                    transmission_backend = TransmissionBackend(InContext(engine, self.gpu), key)
                self._backend = transmission_backend
                self.helios = self._backend.acquire()
        finally:
            if new_context:
                self.gpu.release()

        self.kappa_path = None
        try:
            self.trans, self.limb = None, None
            if transit is not None:
                self._set_up_transmission(dict(transmission))
            # the kappa file of the mixture, written again for every call
            if kappa == "temperature":
                handle, self.kappa_path = tempfile.mkstemp(prefix="phaethon_kappa_", suffix=".dat")
                os.close(handle)
        except BaseException:
            self.close()
            raise

    def _write_trace(self, theta, stage):
        """ writes the parameters and stage of the current call to self.trace_path (to find calls that hang) """
        if getattr(self, "trace_path", None):
            with open(self.trace_path + ".tmp", "w") as f:
                json.dump(dict(stage=stage, time=time.time(), theta={k: float(v) for k, v in theta.items()}), f)
            os.replace(self.trace_path + ".tmp", self.trace_path)

    def __call__(self, theta, keep=False):
        """ returns the Model (band depths in ppm), or None for an invalid composition. keep: attach the HELIOS Result
        and the spectra """
        t_start = time.time()
        run_options = self.make_run_options(theta)
        if run_options is None:
            return None
        # the dayside: HELIOS radiative-convective equilibrium (from the nearest earlier run), or a prescribed profile
        result = limb = None
        if self.eclipse is not None or self.limb is None:
            self._write_trace(theta, "helios")
            result = self.calculate_dayside(theta, run_options)
            if result is None:
                return None
        # the limbs
        if self.transit is not None:
            limb, scale = self.make_limb_atmosphere(theta, result, run_options)
            if limb is None:
                return None
        base = result if result is not None else limb
        rp_rs = self.get_parameter(theta, "Rp_Rs")
        prescribed = getattr(base, "prescribed", False)
        fields = dict(prescribed=prescribed, climate_status="not_run" if prescribed else
                      ("converged" if base.converged else "failed"),
                      converged=prescribed or base.converged, residual=None if prescribed else base.residual,
                      aborted=False if prescribed else base.aborted, T_surface=base.T_surface,
                      p_surface=base.p_surface, f=base.f_factor, T_scale=None, eclipse=None, transit=None)
        # the band eclipse depths
        if self.eclipse is not None:
            self._write_trace(theta, "emission")
            lam, dlam, F_planet, F_star = self.calculate_emission_spectrum(theta, result)
            fields["eclipse"] = self.eclipse.calculate_eclipse_depths(lam, dlam, F_planet, F_star, rp_rs)
            if keep:
                fields["eclipse_spectrum"] = (lam, 1e6 * rp_rs ** 2 * F_planet / F_star)
        # the band transit depths, with the stellar contamination
        if self.transit is not None:
            self._write_trace(theta, "transmission")
            lam, dlam, depth, scale = self.calculate_transit_spectrum(theta, limb, scale)
            fields["transit"] = self.transit.calculate_transit_depths(lam, dlam, depth, self.F_star_t)
            if self.contamination is not None:
                get_value = lambda name: float(theta.get(name, self.fixed.get(name, 0.0)))     # noqa: E731
                T_phot = self.get_parameter(theta, "T_eff")
                fields["transit"] = fields["transit"] * self.contamination.calculate_depth_factor(
                    T_phot, get_value("f_spot"), T_phot + get_value("dT_spot"), get_value("f_fac"),
                    T_phot + get_value("dT_fac"))
            fields["T_scale"] = scale if self.limb is None else None
            if keep:
                fields["transit_spectrum"] = (lam, 1e6 * depth)
        if keep:
            fields["result"] = result
            fields["limb"] = limb
        fields["runtime"] = time.time() - t_start
        return Model(**fields)

    def close(self):
        """ frees HELIOS's GPU memory and removes the kappa file """
        try:
            if self._backend is not None:
                backend, self._backend = self._backend, None
                backend.release()
        finally:
            if self.kappa_path is not None:
                try:
                    os.remove(self.kappa_path)
                except FileNotFoundError:
                    pass
                self.kappa_path = None
