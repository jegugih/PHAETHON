"""Reserve prescribed molecules before solving the remaining gas with FastChem."""
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .equilibrium import normalize_profiles
from .networks import ElementAbundances, get_network
from .species import get_fastchem_name


BUDGET_RTOL = 1.e-8
MAX_BUDGET_STEPS = 64
CHEMISTRY_ITERATIONS = 10000
MAX_SECANT_FACTOR = 8.


def _network(gases, options, free):
    """ gets the network with the reserved molecules excluded """
    return get_network(options, _Network, tuple(gases), free)


def _exclude_molecules(source, destination, symbols):
    """Remove each fixed gas and its coefficient line from a private FastChem table."""
    lines = Path(source).read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip() and line.split()[0] in symbols:
            if ":" not in line or i + 1 >= len(lines) or len(lines[i + 1].split()) < 5:
                raise ValueError(f"invalid FastChem coefficients after {line.strip()}")
            lines[i] = lines[i + 1] = ""
            # FastChem reads a three-line record including the blank separator.
            if i + 2 < len(lines):
                if lines[i + 2].strip():
                    raise ValueError("expected a separator after the FastChem gas record")
                lines[i + 2] = ""
    destination.write_text("".join(lines))


def _molecular_atoms(base, symbol):
    """Count atoms in a fixed neutral molecule, even if an element is absent."""
    if symbol in base.index:
        i = base.index[symbol]
        if symbol in base.elements or base.electrons[i]:
            raise ValueError("element_budget requires neutral molecules as free gases")
        return base.stoichiometry[i]
    # FastChem drops species containing an element omitted from the input file.
    # That element has zero inventory. Still debit the other atoms of the molecule.
    formula = symbol.split("_", 1)[0]
    if not re.fullmatch(r"(?:[A-Z][a-z]?[1-9][0-9]*)+", formula):
        raise ValueError(f"no molecular stoichiometry for {symbol}")
    counts = np.zeros(len(base.elements))
    for atom, count in re.findall(r"([A-Z][a-z]?)([0-9]+)", formula):
        if atom in base.elements:
            counts[base.elements.index(atom)] += int(count)
    return counts


class _Network:
    def __init__(self, gases, free, elements, gas_file, condensates):
        from source.chemistry import Chemistry, FASTCHEM_ALIASES
        base = Chemistry(elements, logk_gas=gas_file, logk_condensates=condensates)
        self.elements = ElementAbundances(base)
        symbols = {}
        for gas in gases:
            symbol = get_fastchem_name(gas)
            if symbol not in base.index:
                symbol = FASTCHEM_ALIASES.get(symbol, symbol)
            if symbol not in base.index and gas not in free:
                raise ValueError(f"FastChem has no {symbol} for {gas} with these elements")
            symbols[gas] = symbol
        if len(set(symbols.values())) != len(gases):
            raise ValueError("duplicate FastChem species in equilibrium mixture")
        fixed = [symbols[g] for g in free]
        self.atoms = np.array([_molecular_atoms(base, s) for s in fixed])
        # Otherwise FastChem could form the very molecules we reserved, removing
        # their atoms twice even if we discarded their calculated VMRs afterwards.
        with TemporaryDirectory(prefix="phaethon_") as tmp:
            path = Path(tmp) / "logK.dat"
            _exclude_molecules(gas_file, path, set(fixed))
            self.solver = Chemistry(elements, logk_gas=str(path), logk_condensates=condensates)
        if self.solver.elements != base.elements or any(s in self.solver.index for s in fixed):
            raise RuntimeError("unexpected FastChem network after excluding free gases")
        self.solver.fastchem.setParameter("nbIterationsChem", CHEMISTRY_ITERATIONS)
        self.retained = {g: self.solver.index[s] for g, s in symbols.items() if g not in free}

    def calculate_inventory(self, options):
        """ returns normalized elemental abundances before reserving the free gases """
        abundances = self.elements.calculate_abundances(options)
        return abundances / abundances.sum()


def _solve_layer(solver, request, inventory, reserved, remainder, scale):
    """Find the number of initial nuclei per final gas particle at this level.

    For a trial scale s the equilibrium pool has max(s * inventory - reserved, 0)
    nuclei per particle. Its size must match FastChem's nuclei per equilibrium
    gas particle times the unreserved VMR, including any condensed material.
    """
    previous = None
    for _ in range(MAX_BUDGET_STEPS):
        residual = np.maximum(scale * inventory - reserved, 0.)
        total = residual.sum()
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("no equilibrium inventory remains")
        solver.fastchem.setElementAbundances((residual / total).tolist())
        answer = solver.new_output()
        solver.fastchem.calcDensities(request, answer)
        if answer.fastchem_flag[0]:
            raise FloatingPointError(f"FastChem failed at {request.pressure[0]:g} bar")
        gases = answer.number_densities[0]
        particles = sum(gases)
        if not particles > 0 or not np.isfinite(particles):
            raise FloatingPointError("invalid equilibrium gas density")
        error = remainder * answer.total_element_density[0] / particles - total
        if abs(error) <= BUDGET_RTOL * total:
            return gases, scale, residual, answer
        # A fixed-point step is usually sufficient for trace species. Use the
        # last two evaluations to accelerate the solve for abundant free gases.
        step = error / inventory[residual > 0].sum()
        if previous is not None:
            s0, e0 = previous
            if error != e0:
                secant = (s0 - scale) * error / (error - e0)
                if 0 < secant / step < MAX_SECANT_FACTOR:
                    step = secant
        previous = scale, error
        # When a bulk gas is free, the remaining pool can be a tiny fraction
        # of the initial inventory. Bound the step by the distance to exhaustion.
        if step < -0.5 * total:
            present = inventory > 0
            empty = np.min(reserved[present] / inventory[present])
            step = max(step, -0.5 * (scale - empty))
        scale += step
    raise FloatingPointError("element budget failed to converge")


def calculate_profiles(gases, options, temperature, pressure_bar, overrides):
    """Return VMRs for prescribed gases and the equilibrium of the remaining atoms."""
    free = tuple(sorted(overrides))
    amounts = np.array([overrides[g] for g in free], dtype=float)
    remainder = 1. - amounts.sum()
    if not free or not set(free) < set(gases) or not 0 < remainder <= 1 or np.any(amounts < 0):
        raise ValueError("invalid prescribed gases or abundances")
    temperature, pressure = map(np.asarray, (temperature, pressure_bar))
    if (temperature.ndim != 1 or not temperature.size or pressure.shape != temperature.shape
            or not np.all(np.isfinite(temperature) & (temperature > 0))
            or not np.all(np.isfinite(pressure) & (pressure > 0))):
        raise ValueError("expected finite positive temperatures and pressures on one grid")
    rainout = options["condensation"] == "rainout"
    if rainout and not np.all(np.diff(pressure) < 0):
        raise ValueError("rainout requires decreasing pressures")
    network = _network(gases, options, free)
    inventory = network.calculate_inventory(options)
    reserved = amounts @ network.atoms
    request = network.solver.new_input()
    request.equilibrium_condensation = options["condensation"] != "none"
    # The fixed gases contribute their own partial pressures to the total.
    columns = []
    scale = 2. * remainder + reserved.sum()
    for t, p in zip(temperature, pressure):
        request.temperature = [float(t)]
        request.pressure = [float(p * remainder)]
        densities, scale, residual, result = _solve_layer(
            network.solver, request, inventory, reserved, remainder, scale)
        columns.append(densities)
        if rainout:
            # Only the equilibrium pool can condense. Carry its loss upward once.
            left = np.maximum(scale * inventory - residual * result.element_cond_degree[0], 0.)
            inventory = left / left.sum()
            scale = left.sum()
    table = np.asarray(columns)
    return normalize_profiles({g: table[:, i] for g, i in network.retained.items()}, overrides)
