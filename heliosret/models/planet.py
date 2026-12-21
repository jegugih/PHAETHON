""" shared stellar inputs, fixed parameters and spectrum requests """
import os
import numpy as np
import h5py
from .. import HELIOS_DIR
from ..data import Dataset
from ..parameters.resolution import get_value, resolve_fixed
from ..parameters.surface import ModelValues, SURFACE_ALIASES, check_cutoff, resolve_surface_values
from ..stellar import resolve_path, find_star_dataset
from ..engines.resources import close_forward
from .configuration import OPACITY_DIR, MAX_SPECTRA_ENGINES, SPECTRUM_RANGE_UM, make_band_dataset


class Planet:
    """ shared by Atmosphere and BareRock: the star, the parameter values, copies, descriptions and forward calls """

    def _set_up_star(self, star, star_name, opacity_dir):
        """ finds the star's spectrum on the wavelengths of the dayside opacity set """
        self.star = resolve_path(star)
        self.opacity_dir = os.path.join(resolve_path(opacity_dir or OPACITY_DIR), "")
        if not os.path.isdir(HELIOS_DIR) and not os.path.isdir(self.opacity_dir):
            raise FileNotFoundError("Missing opacity directory {}. Check HELIOS_DIR.".format(self.opacity_dir))
        self.star_dataset = find_star_dataset(self.star, self.opacity_dir, star_name)[1]
        # the star's name in the file: the dataset without its wavelength grid
        self.star_name = star_name or "/".join(self.star_dataset.strip("/").split("/")[1:])

    def _set_up_cutoff(self, sw_cutoff_um, values):
        """ keeps the original constructor spelling for checkpoint comparisons """
        if "albedo_cutoff_um" in values:
            if sw_cutoff_um is not None:
                raise ValueError("give only one of sw_cutoff_um and albedo_cutoff_um")
            sw_cutoff_um = values.pop("albedo_cutoff_um")
        else:
            self.arguments["sw_cutoff_um"] = sw_cutoff_um
        check_cutoff(sw_cutoff_um)
        self.sw_cutoff_um = None if sw_cutoff_um is None else float(sw_cutoff_um)

    @property
    def albedo_cutoff_um(self):
        """ previous name of the shortwave break wavelength """
        return self.sw_cutoff_um

    def _set_values(self, values, defaults):
        """ keeps the given parameter values (None: not given) over the defaults; refuses unknown names """
        explicit = {name: float(value) for name, value in values.items() if value is not None}
        self.values = ModelValues(resolve_fixed(defaults, overrides=explicit))
        unknown = [name for name in self.values if name not in self.list_parameters()]
        if unknown:
            raise ValueError("unknown parameter(s) {}; the parameters of this model: {}".format(
                unknown, ", ".join(self.list_parameters())))

    def get_value(self, name):
        """ returns a model value or its equivalent orbital coordinate """
        return get_value(self.values, name)

    def make_fixed(self, sampled=(), values=None):
        """ applies retrieval overrides to this planet's defaults """
        return resolve_fixed(self.values, sampled, values)

    def read_star_spectrum(self):
        """ returns (wavelength [um], flux as stored in the star file) of the star on the wavelengths of the dayside
        opacity set """
        with h5py.File(self.star, "r") as f:
            wavelength = np.asarray(f[self.star_dataset.strip("/").split("/")[0] + "/lambda"][:], float) * 1e4
            return wavelength, np.asarray(f[self.star_dataset][:], float)

    def copy(self, **changes):
        """ returns a copy of the model with changed arguments (a parameter value None: back to its default) """
        arguments = dict(self.arguments)
        for old, current in SURFACE_ALIASES.items():
            if old in changes:
                arguments.pop(current, None)
            if current in changes:
                arguments.pop(old, None)
        return type(self)(**dict(arguments, **changes))

    def get_description(self):
        """ returns the model as a dict of its class name and arguments (numbers, strings, lists) """
        return dict(model=type(self).__name__, arguments=dict(self.arguments))

    def calculate_spectra(self, theta=None, eclipse=..., transit=None, **values):
        """ returns the forward Model of the parameters theta and values, the others at the model's values, with its
        spectra kept: eclipse_spectrum and transit_spectrum = (wavelength [um], depth [ppm]), pressure [bar],
        temperature [K] and convective (per layer, bottom up), T_surface [K], f, and the band depths eclipse and
        transit [ppm]. eclipse, transit: a Dataset (its bands), a (lower, upper) wavelength range [um], or None (not
        computed; the transmission needs the opacity-sampling set) """
        # Only models with a thermal calculation have a default eclipse range.
        if eclipse is ...:
            eclipse = None if getattr(self, "transit_only", False) else SPECTRUM_RANGE_UM
        theta = resolve_surface_values(dict(theta or {}, **values))
        unknown = [name for name in theta if name not in self.list_parameters()]
        if unknown:
            raise ValueError("unknown parameter(s) {}; the parameters of this model: {}".format(
                unknown, ", ".join(self.list_parameters())))
        missing = self.find_missing_parameters(set(theta) | set(self.make_fixed(sampled=theta)))
        if missing:
            raise ValueError("no value for: {}".format(", ".join(missing)))
        key = tuple(bands if bands is None or isinstance(bands, Dataset) else tuple(bands)
                    for bands in (eclipse, transit))
        if key not in self._spectra_forwards:
            # Evict before allocation so a sequence of band ranges cannot exhaust GPU memory.
            if len(self._spectra_forwards) >= MAX_SPECTRA_ENGINES:
                oldest = next(iter(self._spectra_forwards))
                close_forward(self._spectra_forwards.pop(oldest))
            self._spectra_forwards[key] = self.make_forward(make_band_dataset("eclipse", eclipse),
                                                            make_band_dataset("transit", transit))
        forward = self._spectra_forwards.pop(key)
        self._spectra_forwards[key] = forward
        # a given parameter overrides the model's value of its alternative
        forward.fixed = self.make_fixed(sampled=theta)
        spectra = forward(theta, keep=True)
        if spectra is None:
            raise ValueError("these parameters give no atmosphere (e.g. mixing ratios that sum to more than 1)")
        return spectra

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """ frees the GPU memory of the engines calculate_spectra made """
        for forward in self._spectra_forwards.values():
            close_forward(forward)
        self._spectra_forwards = {}
