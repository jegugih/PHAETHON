""" caches FastChem initialization separately in each worker and thread """
from collections import OrderedDict
import os
from threading import local

import numpy as np

from ..io.tables import get_file_version

MAX_NETWORKS = 2               # one chemistry network per planet in a paired retrieval
_worker = local()


def get_network(options, make_network, *arguments):
    """ reuses a network only for the same input files, gases and calculation type """
    from source.chemistry import DATA_DIRECTORY, LOGK_GAS, LOGK_CONDENSATES, find_data_file

    # Never reuse a parent's mutable solver in a forked worker.
    if getattr(_worker, "pid", None) != os.getpid():
        _worker.pid = os.getpid()
        _worker.networks = OrderedDict()

    # Identify the physical tables as well as their paths.
    directory = options.get("data_directory") or DATA_DIRECTORY
    files = (find_data_file(options["elements"], directory, "element_abundances"),
             find_data_file(LOGK_GAS, directory), find_data_file(LOGK_CONDENSATES, directory))
    key = make_network, arguments, tuple(map(get_file_version, files))
    networks = _worker.networks
    if key not in networks:
        networks[key] = make_network(*arguments, *files)
        if len(networks) > MAX_NETWORKS:
            networks.popitem(last=False)
    networks.move_to_end(key)
    return networks[key]


class ElementAbundances:
    """ retains the unscaled input inventory for each network """

    def __init__(self, solver):
        from source.chemistry import UNSCALED_ELEMENTS
        self.initial = solver.abundances.copy()
        self.metals = np.array([symbol not in UNSCALED_ELEMENTS for symbol in solver.elements])
        if "C" not in solver.elements or "O" not in solver.elements:
            raise ValueError("c_to_o needs C and O in the element file")
        self.carbon, self.oxygen = (solver.elements.index(symbol) for symbol in ("C", "O"))

    def calculate_abundances(self, options):
        """ scales the metals first, then sets carbon at the requested C/O ratio """
        abundances = self.initial.copy()
        abundances[self.metals] *= options["metallicity"]
        abundances[self.carbon] = options["c_to_o"] * abundances[self.oxygen]
        return abundances


def make_gas_network(elements, gas_file, condensates):
    """ initializes a gas-phase solver with the original element abundances """
    from source.chemistry import Chemistry
    solver = Chemistry(elements, logk_gas=gas_file, logk_condensates=condensates)
    return solver, ElementAbundances(solver)


def get_solver(options):
    """ resets all elemental abundances before a new gas-phase calculation """
    from source.chemistry import Chemistry, DATA_DIRECTORY

    # The condensation and rainout calculations may carry state between layers.
    if options["condensation"] != "none" or options["c_to_o"] is None:
        return Chemistry(options["elements"], data_directory=options.get("data_directory") or DATA_DIRECTORY,
                         metallicity=options["metallicity"], c_to_o=options["c_to_o"],
                         condensation=options["condensation"])

    # HELIOS-EOS sends this complete array to FastChem at the start of calculate_gas.
    solver, inventory = get_network(options, make_gas_network)
    solver.metallicity, solver.c_to_o = options["metallicity"], options["c_to_o"]
    solver.abundances = inventory.calculate_abundances(options)
    return solver
