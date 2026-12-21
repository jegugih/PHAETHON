""" atmospheric model configuration and engine creation """
import os
import importlib
import numpy as np

from ..engines.constants import R_SUN_CM, R_JUP_CM, AU_CM, G_CGS, M_EARTH_G
from ..engines.redistribution import CHI_DEFAULT
from ..engines.resources import register_forward
from ..io.paths import convert_to_stored_path, resolve_path
from ..io.stellar import find_star_dataset
from ..parameters.definitions import (
    PROFILE_TYPES, COUPLED_LIMBS, AEROSOL_PARAMETERS, CONTAMINATION_PARAMETERS, list_composition_parameters,
    list_profile_parameters,
)
from .configuration import (
    SAMPLING_OPACITY_DIR, PARAM_FILE, LAYERS_PER_DECADE, MIN_LAYERS, TOA_RATIO, TOA_PRESSURE_BAR, CRITERION,
    MAX_ITERATIONS, POST_OPTIONS, POST_RANGE_MARGIN, REFERENCE, OVERLAP_METHODS, convert_bar_to_helios,
)
from .planet import Planet


class Atmosphere(Planet):
    """ a planet with an atmosphere on a surface: HELIOS radiative-convective dayside column (redistribution factor f
    from Koll's 2022 formula) for the eclipse, HELIOS-EOS transmission through the limbs for the transit """

    def __init__(self, star, gases, R_star, T_eff, Rp_Rs, a_Rs=None, M_p=None, gravity=None, fill=None,
                 sw_cutoff_um=None, profile="rce", limb=None, aerosols=None, contamination=None,
                 emission="iterative", star_name=None, T_star=None, opacity_dir=None, sampling_opacity_dir=None,
                 layers_per_decade=LAYERS_PER_DECADE, min_layers=MIN_LAYERS, toa_ratio=TOA_RATIO,
                 toa_pressure_bar=TOA_PRESSURE_BAR, criterion=CRITERION, warm_start=True, kappa="temperature",
                 overlap="average", helios=None, transmission=None, post_options=None, forward_class=None, param_file=None, gpu_context="own",
                 equilibrium=None, jacobian_chunk=None, **values):
        """
        star:         HELIOS star file (.h5) with the star's spectrum on the wavelengths of the opacity sets; star_name:
                      the end of its datasets' paths (e.g. "sphinx/l9859"), needed if the file holds several stars
        gases:        HELIOS gas names; the CIA pairs among them are added
        R_star:       stellar radius [R_Sun]
        T_eff:        stellar effective temperature [K] (T_star: the temperature of the spectrum in the star file, if it
                      differs from T_eff)
        Rp_Rs, a_Rs:  radius ratio at the surface or gas reference pressure, orbital distance in stellar radii (or T_eq0 [K] =
                      T_eff (2 a_Rs)^-1/2 among the values)
        M_p, gravity: planet mass [M_Earth] (the surface gravity then follows the radius) or the surface gravity
                      [cm s^-2]
        equilibrium:  FastChem settings dict (elements, data_directory, condensation). Sample log_Z and C_O.
                      For prescribed profiles, free_gases lists species with constant log_x_<gas> VMRs.
                      Their atoms are reserved before equilibrium. Any excess exhausts that element
                      without reducing the fixed VMR. Use element_budget=False for the legacy replacement.
        fill:         a gas or dict of background fractions that makes up the rest: the composition is then given as log_x_<gas> and log_p_surf;
                      without it as log_p_<gas> (partial pressures [bar], the surface pressure their sum)
        sw_cutoff_um: A_sw holds below this wavelength [um] and 0 above; default: a grey A_sw
        profile:      the dayside T-P profile: "rce" (HELIOS radiative-convective equilibrium), or prescribed, without
                      a temperature solution: "isothermal" (T_iso), "madhusudhan_seager" (T0, log_P1, alpha1, alpha2,
                      log_P3, T3), "line2013" (T_int, beta, log_k_th, log_gamma, optional log_gamma2 and alpha); or a
                      dict(type=..., f=<redistribution factor of the reflected light>, P0_bar=...)
        limb:         the limbs' T-P profile, coupled, T_limb(p) = s T_day(p): "dayside" (s = 1), "terminator" and
                      "global" (s from Koll's f, RCE only), "free" (s = T_scale), a number (s); or decoupled, the
                      limbs' own profile of a prescribed type, its parameters with "_limb" (T_iso_limb, ...).
                      Default: "terminator" for RCE, "dayside" for a prescribed dayside
        aerosols:     at the limbs: "cloud" (grey deck, log_p_cloud), "haze" (log_haze, haze_slope), "cloud_haze",
                      "partial" (sectors with cloud, haze, both and none; cover_1..3) or "partial_cloud" (f_cloud)
        contamination: a star_tool/contamination_table.py table: unocculted spots and faculae on the transit depths
                      (f_spot, dT_spot, f_fac, dT_fac)
        emission:     "iterative": the eclipse from the TOA flux of the dayside run (k-distribution bins); "post": from
                      an opacity-sampling pass over the eclipse bands
        opacity_dir, sampling_opacity_dir: k-distribution tables of the dayside runs; opacity-sampling tables of the
                      transmission and of emission "post" (e.g. a ktable/subset_wavelengths.py subset, for less memory)
        layers_per_decade, min_layers, toa_ratio, toa_pressure_bar: the vertical grid: layers per decade of pressure
                      (None: HELIOS's automatic 10.5), their minimum number, and the top, at most at toa_ratio x the
                      surface pressure and at most at toa_pressure_bar
        criterion:    radiative equilibrium criterion of the dayside runs
        jacobian_chunk: maximum profiles per GPU launch of the Newton Jacobian. Smaller chunks use less memory.
        warm_start:   start each dayside run from the nearest earlier one (heliosret.engines.warm_start)
        kappa:        R / c_p of the convective layers (c_p the mixture's molar heat capacity): "temperature" (c_p(T)
                      of the NIST-JANAF tables), "constant" (the gases' values near 300 K) or a number
        overlap:      random overlap of the gases' k-distributions in a bin: "average" (the sorted sums of all pairs of
                      g-points averaged over the g-interval of each g-point) or "interpolation" (interpolated at the
                      g-points, HELIOS v3.1 and the runs before 2026-12-16)
        helios, transmission, post_options: further HELIOS options of every run, settings of the transmission
                      (heliosret.engines.atmosphere.Forward) and HELIOS options of the post-processing pass, over the defaults
        forward_class: "module.Class" of a Forward subclass to use as the engine
        gpu_context:  "own": HELIOS's pycuda in its own CUDA context, so that other CUDA libraries in the process keep
                      the primary one; "primary": all share it (heliosret.engines.gpu); one choice per process
        values:       other parameter values, e.g. A_sw=0.1, log_chi=-1, log_p_CO2=-2 (list_parameters())
        """
        self.arguments = dict(star=convert_to_stored_path(star), gases=list(gases), R_star=R_star, T_eff=T_eff,
                              Rp_Rs=Rp_Rs, a_Rs=a_Rs, M_p=M_p, gravity=gravity, fill=fill,
                              profile=profile, limb=limb, aerosols=aerosols,
                              contamination=None if contamination is None else convert_to_stored_path(contamination),
                              emission=emission, star_name=star_name, T_star=T_star,
                              opacity_dir=None if opacity_dir is None else convert_to_stored_path(opacity_dir),
                              sampling_opacity_dir=(None if sampling_opacity_dir is None
                                                    else convert_to_stored_path(sampling_opacity_dir)),
                              layers_per_decade=layers_per_decade, min_layers=min_layers, toa_ratio=toa_ratio,
                              toa_pressure_bar=toa_pressure_bar, criterion=criterion, warm_start=warm_start,
                              kappa=kappa, overlap=overlap, helios=helios, transmission=transmission,
                              post_options=post_options,
                              forward_class=forward_class, param_file=param_file, gpu_context=gpu_context,
                              **values)
        # a set-up saved before overlap existed (2026-12-16) is one of "interpolation": left out, it stays that set-up
        if overlap == "interpolation":
            del self.arguments["overlap"]
        # the gases and the options
        self.gases, self.fill = list(gases), fill
        if fill is not None:
            from ..parameters.composition import fill_fractions
            fill_fractions(self.gases, fill)
        self.composition = "partial_pressures" if fill is None else "vmr"
        self.profile = dict(type=profile) if isinstance(profile, str) else dict(profile)
        if self.profile.get("type") not in ("rce",) + PROFILE_TYPES:
            raise ValueError("profile must be rce, {} or a dict(type=...)".format(", ".join(PROFILE_TYPES)))
        self.jacobian_chunk = jacobian_chunk
        if jacobian_chunk is not None:
            self.arguments["jacobian_chunk"] = jacobian_chunk
        self.equilibrium = None
        if equilibrium is not None:
            from ..chemistry.equilibrium import chemistry_settings
            if fill is not None:
                raise ValueError("FastChem supplies its own background gases")
            self.equilibrium = chemistry_settings(equilibrium, self.gases, self.profile["type"])
            self.arguments["equilibrium"] = self.equilibrium
            self.composition = "equilibrium"
            if limb is None:
                limb = "dayside"
            if limb != "dayside" and not isinstance(limb, dict) and limb not in PROFILE_TYPES:
                raise ValueError("equilibrium requires unscaled temperatures or a separate prescribed profile")
            if kappa == "temperature":
                kappa = "chemistry"
        self.limb = limb if limb is not None else ("terminator" if self.profile["type"] == "rce" else "dayside")
        if isinstance(self.limb, str) and self.limb in PROFILE_TYPES:
            self.limb = dict(type=self.limb)
        if not (isinstance(self.limb, (int, float, dict)) or self.limb in COUPLED_LIMBS):
            raise ValueError("limb must be one of {}, a number, or one of {}".format(COUPLED_LIMBS, PROFILE_TYPES))
        if self.limb in ("terminator", "global") and self.profile["type"] != "rce":
            raise ValueError("limb '{}' scales the RCE dayside with Koll's f: with a prescribed dayside use dayside, "
                             "free, a number or the limbs' own profile".format(self.limb))
        if aerosols is not None and aerosols not in AEROSOL_PARAMETERS:
            raise ValueError("aerosols must be None or one of {}".format(tuple(AEROSOL_PARAMETERS)))
        if emission not in ("iterative", "post"):
            raise ValueError("emission must be 'iterative' or 'post'")
        self.aerosols, self.emission = aerosols, emission
        self.contamination = None if contamination is None else resolve_path(contamination)
        self._set_up_cutoff(sw_cutoff_um, values)
        # the star and the opacity sets
        self._set_up_star(star, star_name, opacity_dir)
        self.sampling_opacity_dir = os.path.join(resolve_path(sampling_opacity_dir or SAMPLING_OPACITY_DIR), "")
        self.R_star = float(R_star)
        self.T_star = float(T_eff if T_star is None else T_star)
        # the numerical settings
        self.layers_per_decade, self.min_layers, self.toa_ratio = layers_per_decade, min_layers, toa_ratio
        self.toa_pressure_bar, self.criterion, self.warm_start = float(toa_pressure_bar), float(criterion), warm_start
        if equilibrium is not None:
            if kappa == "constant":
                raise ValueError("give a numeric kappa or use chemistry for equilibrium")
        if not (kappa in ("temperature", "constant") or isinstance(kappa, (int, float))
                or (equilibrium is not None and kappa in ("chemistry", "chemistry_equilibrium", "chemistry_ledoux"))):
            raise ValueError("kappa must be 'temperature', 'constant' or a number")
        self.kappa = kappa
        if overlap not in OVERLAP_METHODS:
            raise ValueError("overlap must be 'average' or 'interpolation'")
        self.overlap = overlap
        self.helios, self.transmission = dict(helios or {}), dict(transmission or {})
        self.post_options = dict(post_options or {})
        self.forward_class, self.gpu_context = forward_class, gpu_context
        self.param_file = PARAM_FILE if param_file is None else resolve_path(param_file)
        # the parameter values
        if (M_p is None) == (gravity is None):
            raise ValueError("give the planet mass M_p [M_Earth] or the surface gravity [cm s^-2], one of them")
        self.gravity = None if gravity is None else float(gravity)
        defaults = {"A_sw": 0.0, "log_chi": float(np.log10(CHI_DEFAULT))}
        if self.equilibrium is not None:
            defaults.pop("log_chi")
        if self.limb == "free":
            defaults["T_scale"] = 1.0
        self._set_values(dict(values, T_eff=T_eff, Rp_Rs=Rp_Rs, a_Rs=a_Rs, M_p=M_p), defaults)
        if self.get_value("a_Rs") is None:
            raise ValueError("give the orbital distance a_Rs (or T_eq0)")
        self._spectra_forwards = {}

    def list_parameters(self, composition=None, fill=None):
        """ returns the names of the model's parameters (composition, fill: of another composition than the model's) """
        names = ["Rp_Rs", "a_Rs", "T_eq0", "T_eff", "M_p", "A_sw", "log_chi", "log_k_f"]
        if self.helios.get("planet_type") == "gas":
            names.append("log_p_ref")
        if self.profile["type"] == "rce":
            names.append("f_factor")
        if self.equilibrium is not None:
            names.remove("log_chi")
            names.remove("log_k_f")
            names.extend("log_x_" + gas for gas in self.equilibrium["free_gases"])
        names += list_composition_parameters(self.gases, composition or self.composition,
                                             self.fill if composition is None else fill)
        if self.profile["type"] != "rce":
            names += sum(list_profile_parameters(self.profile["type"]), [])
        if self.limb == "free":
            names.append("T_scale")
        if isinstance(self.limb, dict):
            names += sum(list_profile_parameters(self.limb["type"], "_limb"), [])
        if self.aerosols is not None:
            names += list(AEROSOL_PARAMETERS[self.aerosols])
        if self.contamination is not None:
            names += list(CONTAMINATION_PARAMETERS)
        return names

    def find_missing_parameters(self, given, composition=None, fill=None):
        """ returns what needs a value and is not among the given parameter names: the parameters without a default
        (of a prescribed profile, the limbs' own profile, aerosols) and those of the composition (default: the
        model's) """
        if composition is None:
            composition, fill = self.composition, self.fill
        required = []
        if self.profile["type"] != "rce":
            required += list_profile_parameters(self.profile["type"])[0]
        if isinstance(self.limb, dict):
            required += list_profile_parameters(self.limb["type"], "_limb")[0]
        if self.aerosols is not None:
            required += list(AEROSOL_PARAMETERS[self.aerosols])
        if composition == "equilibrium":
            required += ["log_x_" + gas for gas in self.equilibrium["free_gases"]]
        missing = [name for name in required if name not in given]
        names = list_composition_parameters(self.gases, composition, fill)
        if composition == "partial_pressures":
            if not any(name in given for name in names):
                missing.append("log_p_<gas> of at least one gas")
        elif composition in ("dirichlet", "equilibrium"):
            missing += [name for name in names if name not in given]
        else:
            n_log_ratios = sum(name in given for name in names if name.startswith("clr_"))
            if composition == "clr" and n_log_ratios < len(self.gases) - 1:
                missing.append("clr_<gas> of all gases, or of all but one")
            if "log_p_surf" not in given:
                missing.append("log_p_surf")
        return missing

    def get_value(self, name):
        """ returns the value of a parameter, or what follows from the others for T_eq0, a_Rs and M_p; None without
        one """
        if name == "M_p" and "M_p" not in self.values:
            radius_cm = self.values["Rp_Rs"] * self.R_star * R_SUN_CM
            return self.gravity * radius_cm ** 2 / (G_CGS * M_EARTH_G)
        return super().get_value(name)

    def calculate_gravity(self):
        """ returns the surface gravity [cm s^-2] at the model's values: the given one, or G M_p / R_p^2 """
        if self.gravity is not None:
            return self.gravity
        return G_CGS * self.values["M_p"] * M_EARTH_G / (self.values["Rp_Rs"] * self.R_star * R_SUN_CM) ** 2

    def copy(self, **changes):
        """ returns the model with changed arguments """
        return super().copy(**dict(dict(overlap=self.overlap), **changes))

    def make_reference(self, **changes):
        """ returns the reference model: the copy with REFERENCE (a prescribed dayside keeps its emission, a pass on
        the dayside opacity set) and changes, e.g. sampling_opacity_dir if the model's set does not hold the eclipse
        bands """
        reference = {name: value for name, value in REFERENCE.items()
                     if self.profile["type"] == "rce" or name != "emission"}
        return self.copy(**dict(reference, **changes))

    def make_helios_settings(self):
        """ returns the HELIOS options of every run """
        settings = dict(radius_planet=self.values["Rp_Rs"] * self.R_star * R_SUN_CM / R_JUP_CM,
                        radius_star=self.R_star, temperature_star=self.T_star,
                        orbital_distance=self.get_value("a_Rs") * self.R_star * R_SUN_CM / AU_CM,
                        surface_gravity=self.calculate_gravity(), internal_temperature=0,
                        toa_pressure=convert_bar_to_helios(self.toa_pressure_bar), temperature_solver="newton",
                        use_f_approximation_formula="yes", radiative_equilibrium_criterion=self.criterion,
                        maximum_number_of_iterations=MAX_ITERATIONS,
                        k_coefficients_mixing_method=OVERLAP_METHODS[self.overlap])
        if self.sw_cutoff_um is not None:
            settings["surface_albedo_cutoff"] = self.sw_cutoff_um
        if self.equilibrium is not None:
            settings["use_f_approximation_formula"] = "no"
        settings.update(self.helios)
        return settings

    def make_forward(self, eclipse=None, transit=None, composition=None, fill=None, clr_x_min=None, fixed=None,
                     *, transmission_backend=None):
        """ returns the engine (heliosret.engines.atmosphere.Forward) for eclipse and transit Datasets. composition, fill,
        clr_x_min: the composition parameters of a Retrieval's prior, in place of the model's; fixed: the fixed
        parameters, in place of the model's values """
        from ..engines.atmosphere import Forward
        from ..parameters.composition import CLR_X_MIN
        forward_class = Forward
        if self.forward_class is not None:
            module, name = self.forward_class.rsplit(".", 1)
            forward_class = getattr(importlib.import_module(module), name)
        # the opacity-sampling set: of the post-processed emission, which the transmission then shares, or of the
        # transmission alone
        sampling = post = post_options = transmission = None
        if transit is not None or self.emission == "post":
            star_file, star_dataset = find_star_dataset(self.star, self.sampling_opacity_dir, self.star_name)
            sampling = dict(opacity_dir=self.sampling_opacity_dir, star_file=star_file, star_dataset=star_dataset)
        if self.emission == "post":
            post = sampling
            post_options = dict(POST_OPTIONS)
            if eclipse is not None:
                # the pass covers the eclipse bands only
                lower, upper = eclipse.find_wavelength_range()
                post_options["wavelength_range"] = (lower * (1 - POST_RANGE_MARGIN), upper * (1 + POST_RANGE_MARGIN))
            post_options.update(self.post_options)
        if transit is not None:
            # HELIOS's transmission shares the set of a post-processed emission; another engine reads its own tables
            shared = post is not None and forward_class is Forward
            transmission = dict({} if shared else sampling, temperature=self.limb, aerosols=self.aerosols)
            transmission.update(self.transmission)
        if composition is None:
            composition, fill = self.composition, self.fill
        forward = forward_class(
            self.param_file, self.gases, self.opacity_dir, (self.star, self.star_dataset), self.make_helios_settings(),
            eclipse=eclipse, transit=transit, emission=self.emission, post=post, post_options=post_options,
            transmission=transmission,
            contamination=None if self.contamination is None or transit is None else dict(table=self.contamination),
            composition=composition, fill=fill, clr_x_min=CLR_X_MIN if clr_x_min is None else clr_x_min,
            profile=None if self.profile["type"] == "rce" else self.profile,
            fixed=self.make_fixed() if fixed is None else fixed, warm_start=self.warm_start, kappa=self.kappa,
            layers_per_decade=self.layers_per_decade, min_layers=self.min_layers, toa_ratio=self.toa_ratio,
            gpu_context=self.gpu_context,
            **({"transmission_backend": transmission_backend} if forward_class is Forward else {}),
            **{name: self.arguments[name] for name in ("equilibrium", "jacobian_chunk") if name in self.arguments})
        register_forward(forward)
        return forward
