""" physical constants in the units of the atmospheric and spectral calculations """

# Nominal astronomical lengths in meters and centimeters.
R_SUN_M = 6.957e8
R_JUP_M = 7.1492e7
AU_M = 1.495978707e11
R_SUN_CM = R_SUN_M * 100.
R_JUP_CM = R_JUP_M * 100.
AU_CM = AU_M * 100.

# Gravity and mass for hydrostatic calculations.
G_SI = 6.67430e-11         # m^3 kg^-1 s^-2
G_CGS = 6.67430e-8         # cm^3 g^-1 s^-2
M_EARTH_G = 5.9722e27      # g

# Planck spectra and the Stefan-Boltzmann law.
H_CGS = 6.62607015e-27     # erg s
C_CGS = 2.99792458e10      # cm s^-1
K_B_CGS = 1.380649e-16     # erg K^-1
SIGMA_SI = 5.670374419e-8  # W m^-2 K^-4
SIGMA_CGS = SIGMA_SI * 1e3  # erg s^-1 cm^-2 K^-4
