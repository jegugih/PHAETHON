""" HELIOS species database (masses, CIA partners), loaded without CUDA """
from functools import lru_cache
import importlib.util
import os

from ..io.paths import HELIOS_DIR


@lru_cache(maxsize=1)
def get_database():
    """ loads the HELIOS-EOS species database on first use without importing CUDA """
    path = os.path.join(HELIOS_DIR, "source", "species_database.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing HELIOS-EOS species database at {path}. Check HELIOS_DIR.")
    spec = importlib.util.spec_from_file_location("_helios_species_database", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_fastchem_name(name):
    """ returns the FastChem symbol for a HELIOS-EOS gas """
    return get_database().species_lib[name].fc_name


def get_mass(name):
    """ returns the molecular mass of a HELIOS species [amu] """
    return float(get_database().species_lib[name].weight)


def find_cia_partners(name):
    """ returns the two HELIOS gases of a CIA species, by their FastChem names """
    partners = []
    sdb = get_database()
    for fastchem_name in sdb.species_lib[name].fc_name.split("&"):
        matches = [k for k, v in sdb.species_lib.items() if v.fc_name == fastchem_name and not k.startswith("CIA")]
        if not matches:
            raise ValueError("CIA pair {}: no species with FastChem name {}".format(name, fastchem_name))
        partners.append(matches[0])
    return tuple(partners)


def find_cia_pairs(gases, directory, kind):
    """ returns the CIA species of HELIOS whose two partners are among gases and that have a table in directory
    (kind: 'kdistr' or 'sampling') """
    pairs = []
    for name in get_database().species_lib:
        if not name.startswith("CIA") or name.endswith(("_norm", "_eq")):
            continue
        try:
            first, second = find_cia_partners(name)
        except ValueError:
            continue
        if first not in gases or second not in gases:
            continue
        if any(os.path.isfile(os.path.join(directory, "{}_opac_ip_{}{}.h5".format(name, kind, layout)))
               for layout in ("", "_compact")):
            pairs.append(name)
    return pairs
