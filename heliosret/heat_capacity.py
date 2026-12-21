""" keeps the original heat_capacity imports available """
from .chemistry.heat_capacity import (
    R_GAS, TABLE_FILE, MONATOMIC, FILE_TEMPERATURES, FILE_PRESSURES, ERG_PER_JOULE, _table, _file_columns,
    read_heat_capacities, list_gases, calculate_heat_capacity, calculate_mixture_heat_capacity, calculate_kappa,
    write_kappa_file,
)
