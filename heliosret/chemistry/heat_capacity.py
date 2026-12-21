""" Molar heat capacities at constant pressure c_p(T) [J K^-1 mol^-1] of the gases as ideal gases (NIST-JANAF tables,
heat_capacities.dat) and the adiabatic coefficient kappa = R / c_p of a mixture (molar heat capacities add; R the gas
constant), written as a HELIOS kappa file. """
import os
import numpy as np
from scipy.interpolate import PchipInterpolator

# R / c_p of the pure gases near 300 K (kappa "constant"); mixture: 1 / sum(x_i / kappa_i) (molar heat capacities add)
KAPPA = {"N2": 0.2857, "O2": 0.2827, "H2": 0.2885, "CO": 0.2857, "CO2": 0.2242, "H2O": 0.2474, "SO2": 0.2085,
         "CH4": 0.2330, "NH3": 0.2367, "H2S": 0.2431, "O3": 0.2121, "N2O": 0.2154, "He": 0.4, "Ar": 0.4}

R_GAS = 8.314462618             # J K^-1 mol^-1
TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heat_capacities.dat")
MONATOMIC = ("He", "Ar")        # c_p = 5/2 R
# the kappa file: HELIOS interpolates on temperatures at equal steps and pressures at equal steps of the logarithm
FILE_TEMPERATURES = np.arange(100.0, 3000.0 + 1.0, 25.0)        # K; HELIOS holds the end values beyond
FILE_PRESSURES = (1e-6, 1e12)   # 1e-6 bar (HELIOS's unit): an ideal gas, the same values at both
ERG_PER_JOULE = 1e7

_table = None                   # (temperatures [K], {gas: c_p there}) of TABLE_FILE
_file_columns = {}              # {gas: c_p at FILE_TEMPERATURES}


def read_heat_capacities():
    """ returns the temperatures [K] and {gas: c_p [J K^-1 mol^-1] there} of the table """
    global _table
    if _table is None:
        with open(TABLE_FILE) as file:
            gases = [line for line in file if line.startswith("#")][-1].split()[2:]
        columns = np.loadtxt(TABLE_FILE, unpack=True)
        _table = (columns[0], dict(zip(gases, columns[1:])))
    return _table


def list_gases():
    """ returns the gases with a heat capacity """
    return list(read_heat_capacities()[1]) + list(MONATOMIC)


def calculate_heat_capacity(gas, temperature):
    """ returns c_p [J K^-1 mol^-1] of a gas at temperature [K]: the table interpolated (monotone cubic), its end
    values beyond it """
    temperature = np.asarray(temperature, float)
    if gas in MONATOMIC:
        return np.full(temperature.shape, 2.5 * R_GAS)
    temperatures, table = read_heat_capacities()
    if gas not in table:
        raise ValueError("no heat capacity for {}; the gases: {}".format(gas, ", ".join(list_gases())))
    return PchipInterpolator(temperatures, table[gas])(np.clip(temperature, temperatures[0], temperatures[-1]))


def calculate_mixture_heat_capacity(x, temperature=FILE_TEMPERATURES):
    """ returns c_p [J K^-1 mol^-1] of the mixture with the mixing ratios {gas: x} at temperature [K] """
    if temperature is FILE_TEMPERATURES:
        for gas in x:
            if gas not in _file_columns:
                _file_columns[gas] = calculate_heat_capacity(gas, FILE_TEMPERATURES)
        return sum(value * _file_columns[gas] for gas, value in x.items())
    return sum(value * calculate_heat_capacity(gas, temperature) for gas, value in x.items())


def calculate_kappa(x, temperature):
    """ returns kappa = R / c_p of the mixture with the mixing ratios {gas: x} at temperature [K] """
    return R_GAS / calculate_mixture_heat_capacity(x, temperature)


def write_kappa_file(path, x, heat_capacity=None):
    """ writes the HELIOS kappa file (kappa_value "file") of the mixture with the mixing ratios {gas: x}: temperature
    [K], pressure [1e-6 bar], kappa, c_p [erg mol^-1 K^-1] at FILE_TEMPERATURES and FILE_PRESSURES. heat_capacity:
    c_p [J K^-1 mol^-1] at FILE_TEMPERATURES, in place of the mixture's """
    c_p = calculate_mixture_heat_capacity(x) if heat_capacity is None else np.asarray(heat_capacity, float)
    rows = np.array([(T, p, R_GAS / value, value * ERG_PER_JOULE) for T, value in zip(FILE_TEMPERATURES, c_p)
                     for p in FILE_PRESSURES])
    # HELIOS skips two lines
    np.savetxt(path, rows, fmt="%.2f %.6e %.8e %.8e", comments="",
               header="kappa = R / c_p of {}\ntemp.[K] press.[1e-6bar] delad c_p[erg mol^-1 K^-1]".format(
                   ", ".join("{} {:.6g}".format(gas, value) for gas, value in x.items())))
