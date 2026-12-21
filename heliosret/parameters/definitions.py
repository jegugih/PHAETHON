""" the parameters of the forward models: their names by model option, meanings and plot labels. <gas> a gas of the
model, <k> an index from 1, <group> a data group, <kind> "eclipse" or "transit" """
import re

from .surface import get_surface_name

COUPLED_LIMBS = ("dayside", "terminator", "global", "free")
COMPOSITIONS = ("partial_pressures", "vmr", "dirichlet", "clr", "equilibrium")
# parameters of the prescribed temperature profiles: (required, optional); pressures in bar
PROFILE_PARAMETERS = {"isothermal": (("T_iso",), ()),
                      "madhusudhan_seager": (("T0", "log_P1", "alpha1", "alpha2", "log_P3", "T3"), ()),
                      "line2013": (("T_int", "beta", "log_k_th", "log_gamma"), ("log_gamma2", "alpha"))}
PROFILE_TYPES = tuple(PROFILE_PARAMETERS)
AEROSOL_PARAMETERS = {"cloud": ("log_p_cloud",), "haze": ("log_haze", "haze_slope"),
                      "cloud_haze": ("log_p_cloud", "log_haze", "haze_slope"),
                      "partial": ("log_p_cloud", "log_haze", "haze_slope", "cover_1", "cover_2", "cover_3"),
                      "partial_cloud": ("log_p_cloud", "f_cloud")}
CONTAMINATION_PARAMETERS = ("f_spot", "dT_spot", "f_fac", "dT_fac")
# a parameter that replaces another one: sampling or fixing one of a pair drops the other
ALTERNATIVES = (("a_Rs", "T_eq0"), ("log_chi", "log_k_f"))
MEANINGS = {
    "mu": "mean molecular weight [g mol^-1]",
    "T_surface": "surface temperature [K]",
    "f": "heat redistribution factor",
    "log_Z": "log10 metal abundance relative to the supplied FastChem element file",
    "C_O": "carbon-to-oxygen number ratio at fixed oxygen",
    "f_factor": "fraction of incident stellar flux heating the RCE column",
    "depth_c_ppm": "flat transit depth of the companion [ppm]",
    "baseline_b_ppm": "common primary transit depth offset [ppm]",
    "baseline_c_ppm": "common companion transit depth offset [ppm]",
    "Rp_Rs": "planet-to-star radius ratio at the surface or gas reference pressure",
    "log_p_ref": "log10 pressure at the reference radius of a gas planet [bar]",
    "a_Rs": "orbital distance in stellar radii",
    "T_eq0": "T_eff (2 a_Rs)^-1/2 [K], in place of a_Rs",
    "T_eff": "stellar effective temperature [K]",
    "M_p": "planet mass [M_Earth]; the surface gravity follows",
    "A_sw": "shortwave surface albedo (grey without a cutoff)",
    "sw_cutoff_um": "wavelength where the surface albedo drops to zero [um]",
    "f_beam": "thermal beaming: fraction of the projected dayside disk at the substellar temperature",
    "log_chi": "log10 of Koll's (2022) heat-engine efficiency",
    "log_k_f": "log10 of k in Koll's f formula, in place of log_chi",
    "log_p_surf": "log10 surface pressure [bar]",
    "T_scale": "limb temperatures / dayside temperatures",
    "T_iso": "temperature of the isothermal profile [K]",
    "T0": "Madhusudhan & Seager (2009): temperature at the top [K]",
    "log_P1": "Madhusudhan & Seager: log10 pressure of the first boundary [bar]",
    "alpha1": "Madhusudhan & Seager: slope of the upper layer",
    "alpha2": "Madhusudhan & Seager: slope of the middle layer",
    "log_P3": "Madhusudhan & Seager: log10 pressure of the isothermal layer's top [bar]",
    "T3": "Madhusudhan & Seager: temperature of the isothermal layer [K]",
    "T_int": "Line et al. (2013): internal temperature [K]",
    "beta": "Line et al.: irradiation temperature / T_eq0",
    "log_k_th": "Line et al.: log10 thermal opacity [cm^2 g^-1]",
    "log_gamma": "Line et al.: log10 visible / thermal opacity",
    "log_gamma2": "Line et al.: log10 visible / thermal opacity of the second visible channel",
    "alpha": "Line et al.: share of the second visible channel",
    "log_p_cloud": "log10 pressure of the grey cloud deck at the limbs [bar]",
    "log_haze": "log10 haze amplitude at the limbs (x H2 Rayleigh at 0.35 um)",
    "haze_slope": "haze slope at the limbs (extinction ~ wavelength^slope)",
    "f_cloud": "fraction of the limbs with the cloud deck",
    "f_spot": "covering fraction of unocculted spots",
    "dT_spot": "spot temperature - T_eff [K]",
    "f_fac": "covering fraction of unocculted faculae",
    "dT_fac": "facula temperature - T_eff [K]",
}
LABELS = {
    "log_Z": r"$\log_{10}(Z/Z_0)$", "C_O": "C/O", "f_factor": r"$f$",
    "depth_c_ppm": r"$D_c$ (ppm)",
    "log_p_ref": r"$\log_{10} P_\mathrm{ref}$ (bar)",
    "Rp_Rs": r"$R_p/R_\star$", "a_Rs": r"$a/R_\star$", "T_eq0": r"$T_\mathrm{eq,0}$ (K)",
    "T_eff": r"$T_\mathrm{eff}$ (K)",
    "M_p": r"$M_p$ ($M_\oplus$)", "A_sw": r"$A_\mathrm{sw}$", "f_beam": r"$f_\mathrm{beam}$", "log_chi": r"$\log\,\chi$",
    "sw_cutoff_um": r"$\lambda_\mathrm{sw}$ ($\mu$m)",
    "log_k_f": r"$\log\,k$", "log_p_surf": r"$\log\,P_\mathrm{surf}$ (bar)",
    "T_scale": r"$T_\mathrm{limb}/T_\mathrm{day}$",
    "T_iso": r"$T_\mathrm{iso}$ (K)", "T0": r"$T_0$ (K)", "log_P1": r"$\log\,P_1$ (bar)", "alpha1": r"$\alpha_1$",
    "alpha2": r"$\alpha_2$", "log_P3": r"$\log\,P_3$ (bar)", "T3": r"$T_3$ (K)", "T_int": r"$T_\mathrm{int}$ (K)",
    "beta": r"$\beta$", "log_k_th": r"$\log\,\kappa_\mathrm{th}$", "log_gamma": r"$\log\,\gamma$",
    "log_gamma2": r"$\log\,\gamma_2$", "alpha": r"$\alpha$", "log_p_cloud": r"$\log\,P_\mathrm{cloud}$ (bar)",
    "log_haze": r"$\log\,a_\mathrm{haze}$", "haze_slope": r"$\gamma_\mathrm{haze}$", "f_cloud": r"$f_\mathrm{cloud}$",
    "f_spot": r"$f_\mathrm{spot}$", "dT_spot": r"$\Delta T_\mathrm{spot}$ (K)", "f_fac": r"$f_\mathrm{fac}$",
    "dT_fac": r"$\Delta T_\mathrm{fac}$ (K)",
    # derived quantities
    "mu": r"$\mu$ (g mol$^{-1}$)", "T_surface": r"$T_\mathrm{surf}$ (K)", "f": r"$f$",
}
# parameters that every fit shares and rarely reads: left out of the default corner plot
NUISANCE = ("Rp_Rs", "a_Rs", "T_eq0", "T_eff", "M_p")


def format_gas(gas):
    """ returns a gas name in mathtext, e.g. \\mathrm{CO_{2}} """
    return r"\mathrm{" + re.sub(r"(\d+)", r"_{\1}", gas) + "}"


def list_composition_parameters(gases, composition, fill=None):
    """ returns the names of the composition parameters of gases """
    if composition == "equilibrium":
        return ["log_Z", "C_O", "log_p_surf"]
    if composition == "partial_pressures":
        return ["log_p_" + gas for gas in gases]
    if composition == "vmr":
        background = fill if isinstance(fill, dict) else (fill,)
        return ["log_x_" + gas for gas in gases if gas not in background] + ["log_p_surf"]
    if composition == "dirichlet":
        return ["dir_{}".format(k) for k in range(1, len(gases))] + ["log_p_surf"]
    if composition == "clr":
        return ["clr_" + gas for gas in gases] + ["log_p_surf"]
    raise ValueError("composition must be one of {}".format(COMPOSITIONS))


def list_profile_parameters(profile_type, suffix=""):
    """ returns the (required, optional) parameter names of a prescribed profile, each with suffix """
    required, optional = PROFILE_PARAMETERS[profile_type]
    return [name + suffix for name in required], [name + suffix for name in optional]


def describe_parameter(name, prefixes=()):
    """ returns the meaning of a parameter name """
    for prefix in prefixes:
        if prefix and name.startswith(prefix):
            return f"{prefix[:-1]} {describe_parameter(name.removeprefix(prefix))}"
    name = get_surface_name(name)
    if name in MEANINGS:
        return MEANINGS[name]
    if name.endswith("_limb") and name[:-len("_limb")] in MEANINGS:
        return MEANINGS[name[:-len("_limb")]] + ", of the limbs' own profile"
    if name.startswith("log_p_"):
        return "log10 partial pressure of {} [bar]".format(name[len("log_p_"):])
    if name.startswith("log_x_"):
        return "log10 volume mixing ratio of {}".format(name[len("log_x_"):])
    if name.startswith("dir_"):
        return "stick-breaking fraction {} of the Dirichlet mixing ratios".format(name[len("dir_"):])
    if name.startswith("clr_"):
        return "centered log-ratio of {}".format(name[len("clr_"):])
    if name.startswith("cover_"):
        return "stick-breaking fraction {} of the limb sectors (cloud, haze, both, clear)".format(name[len("cover_"):])
    if name.startswith("offset_"):
        return "offset added to the model of the {} bands [ppm]".format(name[len("offset_"):])
    if name.startswith("jitter_"):
        return "white noise of the {} bands, added in quadrature [ppm]".format(name[len("jitter_"):])
    return ""


def make_label(name, albedo_cutoff=False, prefixes=()):
    """ returns the plot label of a parameter or derived quantity """
    for prefix in prefixes:
        if prefix and name.startswith(prefix):
            return f"{prefix[:-1]} {make_label(name.removeprefix(prefix), albedo_cutoff)}"
    name = get_surface_name(name)
    if name in LABELS:
        return LABELS[name]
    if name.endswith("_limb") and name[:-len("_limb")] in LABELS:
        label = LABELS[name[:-len("_limb")]]
        return label.replace("$", r"$", 1) + " (Limb)"
    if name.startswith("log_p_"):
        return r"$\log\,p_{{{}}}$ (bar)".format(format_gas(name[len("log_p_"):]))
    if name.startswith("log_x_"):
        return r"$\log\,\mathrm{{VMR}}_{{{}}}$".format(format_gas(name[len("log_x_"):]))
    if name.startswith("clr_"):
        return r"$\xi_{{{}}}$".format(format_gas(name[len("clr_"):]))
    if name.startswith("dir_"):
        return r"$v_{{{}}}$".format(name[len("dir_"):])
    if name.startswith("cover_"):
        return r"$c_{{{}}}$".format(name[len("cover_"):])
    if name.startswith("offset_"):
        return "Offset {} (ppm)".format(name[len("offset_"):])
    if name.startswith("jitter_"):
        return "Jitter {} (ppm)".format(name[len("jitter_"):].capitalize())
    return name
