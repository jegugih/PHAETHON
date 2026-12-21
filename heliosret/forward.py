""" Forward model: HELIOS dayside column (Koll f) -> eclipse depths, from the TOA flux of the iterative run
(k-distribution bins) or from an opacity-sampling post-processing pass; transmission (HELIOS-EOS helios_transmission)
of the same composition through the limbs, whose T-P profile is coupled to the dayside profile or decoupled from it.

Parameters (theta, a dict; unsampled ones come from `fixed`, then from the HELIOS settings):
    log_p_<gas>   log10 partial pressure [bar]                  (composition "partial_pressures"; BOA = their sum)
    log_x_<gas>   log10 mixing ratio, log_p_surf [bar]          (composition "vmr"; the `fill` gas makes up the rest)
    dir_1..dir_n-1, log_p_surf                                  (composition "dirichlet": stick-breaking fractions,
                  x_1 = dir_1, x_k = dir_k (1 - x_1 - ... - x_k-1), x_n the rest; dir_k ~ Beta(a, (n - k) a) gives a
                  symmetric Dirichlet(a) on the mixing ratios, see make_dirichlet_priors)
    clr_<gas>, log_p_surf                                       (composition "clr": centered log-ratios xi_i =
                  ln(x_i / g(x)), g the geometric mean of the n mixing ratios x; x = exp(xi) / sum exp(xi). All n
                  (Piette et al. 2022) or all but the filler's, xi_n = -sum xi_i, compositions with an x below
                  clr_x_min rejected (Benneke & Seager 2012; clr_x_min = 0 for Damiano & Hu 2021); see
                  make_clr_priors)
    A_sw          shortwave surface albedo
    sw_cutoff_um  wavelength [um] where a bare surface becomes black
    log_chi       log10 of Koll's (2022) heat-engine efficiency chi; k of the f formula from Koll's Eq. 9 with the
                  sampled mean molecular weight (k ~ mu^4/3 g a / chi)
    log_k_f       log10 of k in Koll's f formula (HELIOS f_approximation_constant_k), if log_chi is not used
    T_eq0         T_star (R_star / 2a)^1/2 [K]; sets the orbital distance (or a_Rs, a/R*: T_eq0 = T_eff (2 a_Rs)^-1/2)
    T_eff         stellar temperature for the eclipse-depth denominator: F_* x B(T_eff) / B(T_star)
    Rp_Rs         planet-to-star radius ratio (the radius at the surface)
    T_scale       limb T-P profile = T_scale x dayside profile (transmission temperature "free")
    f_beam        BareRockForward thermal beaming: fraction of the projected dayside disk at the substellar temperature
    <name>_limb   parameters of a decoupled limb profile (transmission temperature dict(type=...)), e.g. T_iso_limb
    M_p           planet mass [M_Earth]: surface gravity G M_p / R_p^2 with R_p = Rp_Rs R_* (without it the gravity
                  of the HELIOS settings)
    log_p_cloud   log10 pressure [bar] of a grey cloud deck at the limbs (transmission aerosols)
    log_haze, haze_slope  log10 a and gamma of a parametric haze at the limbs, extinction a sigma_0 (lambda /
                  lambda_0)^gamma per molecule (sigma_0 the H2 Rayleigh cross section at lambda_0 = 0.35 um)
    cover_1..3    stick-breaking fractions of the limb sectors with cloud only, haze only, cloud and haze, and clear
                  (aerosols "partial"; make_coverage_priors gives a flat Dirichlet)
    f_cloud       fraction of the limbs with the cloud deck, the rest clear (aerosols "partial_cloud")
"""

# These names are also used by saved runs, external forward engines and analysis scripts.
from .composition import (
    CLR_ACCEPTANCE_CHUNK, CLR_ACCEPTANCE_DRAWS, CLR_VARIANTS, CLR_X_MIN, COVERAGE_SECTORS, DAMIANO_BIN,
    DAMIANO_DRAWS, X_MIN, calculate_clr_bounds, calculate_clr_log_acceptance, calculate_damiano_prior,
    convert_fractions_to_mixing_ratios, convert_log_ratios_to_mixing_ratios, make_clr_priors,
    make_coverage_priors, make_dirichlet_priors,
)
from .engines.radiation import (
    AU_M, CHI_DEFAULT, C_CGS, F_DAYSIDE, G_CGS, H_CGS, KAPPA, KOLL_C_D, KOLL_N_LW, K_B_CGS, K_F_DEFAULT,
    M_EARTH_G, R_GAS, R_JUP_M, R_SUN_M, SIGMA_CGS, SIGMA_SI, _planck_um, calculate_temperature_scale,
    koll_epsilon, koll_k, planck_ratio, read_star_flux,
)
from .engines.prediction import Model
from .engines.bare_rock import BareRockForward, N_FIXED_POINT, N_THERMAL_FRACTION
from .engines.atmosphere import AEROSOLS, Forward, SUB_SHELLS, TOP_PRESSURE_BAR, TRANSIT_RANGE_MARGIN
from .parameters import AEROSOL_PARAMETERS, PROFILE_TYPES, COUPLED_LIMBS as TRANSIT_TEMPERATURE
from . import HELIOS_DIR, heat_capacity, species
from .gpu import InContext, make_own_context, share_primary_context
from .warm_start import WarmStarts, convert_run_options_to_vector
