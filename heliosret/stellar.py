"""Resolve HELIOS data paths and match HDF5 stellar spectra to opacity grids."""
import os

import h5py
import numpy as np

from . import HELIOS_DIR

STAR_GRID_TOLERANCE = 1e-6      # relative agreement of a star file's wavelengths with an opacity set's
OPACITY_FILE_ENDINGS = ("_opac_ip_kdistr.h5", "_opac_ip_sampling.h5", "_opac_ip.h5")


def resolve_path(path):
    """ returns the absolute path of a path given as absolute, or relative to the working directory or HELIOS_DIR """
    path = os.path.expanduser(path)
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(HELIOS_DIR, path)


def convert_to_stored_path(path):
    """ returns a path as a model keeps it: absolute, or relative to HELIOS_DIR if it is found only there """
    path = os.path.expanduser(path)
    return os.path.abspath(path) if os.path.isabs(path) or os.path.exists(path) else path


def read_opacity_wavelengths(opacity_dir):
    """ returns the wavelengths [cm] of an opacity set, from its first gas table """
    for name in sorted(os.listdir(opacity_dir)):
        if name.endswith(OPACITY_FILE_ENDINGS) and not name.startswith("CIA"):
            with h5py.File(os.path.join(opacity_dir, name), "r") as f:
                return np.asarray(f["center wavelengths" if "center wavelengths" in f else "wavelengths"][:], float)
    raise ValueError("no opacity table (*{}) in {}".format(", *".join(OPACITY_FILE_ENDINGS), opacity_dir))


def list_star_datasets(star_file):
    """ returns {dataset: number of wavelengths} of the stellar spectra in a HELIOS star file """
    spectra = {}

    def collect(name, node):
        if isinstance(node, h5py.Dataset) and node.ndim == 1 and name.split("/")[-1] != "lambda":
            spectra["/" + name] = node.shape[0]

    with h5py.File(star_file, "r") as f:
        f.visititems(collect)
    return spectra


def find_star_dataset(star_file, opacity_dir, star_name=None):
    """ returns (file, dataset) of the stellar spectrum on the wavelengths of an opacity set: in the set's own star.h5
    (a wavelength subset) or in star_file. star_name: the end of the dataset's path (e.g. "sphinx/l9859"), needed
    where several spectra lie on those wavelengths """
    wavelengths = read_opacity_wavelengths(opacity_dir)
    own_file = os.path.join(opacity_dir, "star.h5")
    found = {}
    for path in ([own_file] if os.path.isfile(own_file) else []) + [star_file]:
        spectra = list_star_datasets(path)
        found[path] = sorted(spectra)
        matches = [dataset for dataset, length in spectra.items() if length == len(wavelengths)
                   and (star_name is None or dataset.endswith("/" + star_name.strip("/")))]
        # a grid with its own wavelengths in the file has to be this one
        with h5py.File(path, "r") as f:
            matches = [dataset for dataset in matches if dataset.split("/")[1] + "/lambda" not in f or np.allclose(
                f[dataset.split("/")[1] + "/lambda"][:], wavelengths, rtol=STAR_GRID_TOLERANCE)]
        if len(matches) == 1:
            return path, matches[0]
        if len(matches) > 1:
            raise ValueError("{} holds several stellar spectra on the wavelengths of {}: give star_name, one of "
                             "{}".format(path, opacity_dir, ["/".join(m.split("/")[2:]) for m in matches]))
    raise ValueError("no stellar spectrum{} on the {} wavelengths of {}; found: {}".format(
        "" if star_name is None else " '{}'".format(star_name), len(wavelengths), opacity_dir, found))


def find_finest_star_dataset(star_file, star_name):
    """ returns the dataset of the star star_name on the finest wavelength grid of star_file that has its wavelengths
    (<grid>/lambda) """
    spectra = list_star_datasets(star_file)
    with h5py.File(star_file, "r") as f:
        candidates = {dataset: length for dataset, length in spectra.items()
                      if dataset.endswith("/" + star_name.strip("/")) and dataset.split("/")[1] + "/lambda" in f}
    if not candidates:
        raise ValueError("no stellar spectrum '{}' with wavelengths in {}; found: {}".format(star_name, star_file,
                                                                                             sorted(spectra)))
    return max(candidates, key=candidates.get)
