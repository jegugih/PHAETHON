# PHAETHON

Retrieval wrapper for HELIOS-EOS

PHAETHON fits exoplanet transmission and eclipse spectra with the Nautilus nested sampler.
It supports prescribed temperature profiles, radiative–convective equilibrium (RCE),
free molecular abundances, FastChem equilibrium chemistry and bare rocky surfaces.

## Installation

Install the Python package from this checkout. Its import name is `heliosret`.

```bash
python -m pip install .
python -m unittest discover -s tests
```

The likelihood tests run on a CPU with the Python dependencies alone.
Atmospheric forward models require a separate HELIOS-EOS installation with CUDA,
PyCUDA, matching stellar spectra and opacity tables. The HELIOS-EOS repository
currently requires separate access. Equilibrium chemistry also needs `pyfastchem`
and the FastChem input tables. The chemistry integration tests skip when these
resources are unavailable.

Set the paths before importing PHAETHON. Replace these examples with your own paths.

```bash
export HELIOS_DIR=/path/to/helios_eos
export FASTCHEM_DATA=/path/to/FastChem/input
```

## Bare-surface emission retrieval

Fit seven synthetic eclipse depths for a planet with the geometry of TRAPPIST-1 b.
The surface albedo is `A_sw` below `sw_cutoff_um` (µm) and zero at longer wavelengths.
`f_beam` is the fraction of the visible disk that radiates at the substellar temperature.

PHAETHON computes thermal emission on the CPU. This example reads the stellar
spectrum from `input/trappist1_sphinx_allgrids.h5` and wavelength-bin widths
from a gas opacity table in `ktable/output/r50_g12/` under `HELIOS_DIR`.
It does not run the HELIOS-EOS atmospheric solver.

```python
import heliosret as hr

surface = hr.BareRock(
    star="input/trappist1_sphinx_allgrids.h5",
    T_eff=2566, Rp_Rs=0.08583, a_Rs=20.82,
)
data = hr.Dataset.from_bins(
    "eclipse",
    lo_um=[4, 5, 6, 7, 8, 10, 13],
    hi_um=[5, 6, 7, 8, 10, 13, 17],
    depth_ppm=[18, 49, 116, 231, 315, 468, 741],
    err_ppm=[4, 5, 7, 10, 12, 14, 18],
)

with hr.Retrieval(surface, data) as fit:
    fit.add_uniform_prior("A_sw", 0, 1)
    fit.add_uniform_prior("sw_cutoff_um", 4, 9)
    fit.add_uniform_prior("f_beam", 0, 1)
    posterior = fit.run("runs/bare_surface", n_live=100, n_eff=500, seed=42)

print(posterior.get_summary())
```

## Atmospheric transmission retrieval

Fit a synthetic transit spectrum of a gas planet around an M dwarf. HELIOS-EOS
solves for radiative–convective equilibrium with FastChem at each trial.
The limb uses the same temperature and composition profiles as the dayside.
The grey cloud deck affects transmission only.

The five free parameters are the pressure at the fixed radius (`log_p_ref`),
heat redistribution factor (`f_factor`), cloud-top pressure (`log_p_cloud`),
metallicity (`log_Z`) and carbon-to-oxygen number ratio (`C_O`).
Use base-10 logs for pressures in bar and for metallicity relative to solar.
The lower boundary stays at 10 bar. `R_star` is in solar radii and `gravity` in cm/s².

This example needs CUDA, `pyfastchem`, the stellar file below and the
`r50_g12` and `r10000_new` grids under `$HELIOS_DIR/ktable/output/`.
A full fit can take hours. To preview one transit spectrum, replace the
`fit.run(...)` and summary lines with `print(fit.calculate_model(fit.find_prior_medians()).transit)`
inside the `with` block.

```python
import heliosret as hr

planet = hr.Atmosphere(
    star="input/l9859_cadieux_allgrids.h5",
    R_star=0.3155, T_eff=3415, Rp_Rs=0.09, a_Rs=4.5, gravity=1100,
    gases=["H2", "He", "H2O", "CH4", "CO", "CO2", "N2", "NH3"],
    profile="rce", equilibrium={}, limb="dayside", aerosols="cloud",
    helios={"planet_type": "gas", "internal_temperature": 100},
    log_p_surf=1, jacobian_chunk=4,
)
data = hr.Dataset.from_bins(
    "transit",
    lo_um=[2.9, 3.1, 3.3, 3.5, 3.7, 3.9, 4.1, 4.3, 4.5, 4.7, 4.9],
    hi_um=[3.1, 3.3, 3.5, 3.7, 3.9, 4.1, 4.3, 4.5, 4.7, 4.9, 5.1],
    depth_ppm=[9145, 8969, 8919, 8851, 8822, 8819, 9136, 9400, 9070, 8997, 9009],
    err_ppm=[40] * 11,
)

with hr.Retrieval(planet, data, nonconverged="reject") as fit:
    fit.add_uniform_prior("log_p_ref", -5, 1)
    fit.add_uniform_prior("f_factor", 0.25, 2 / 3)
    fit.add_uniform_prior("log_p_cloud", -5, 0)
    fit.add_uniform_prior("log_Z", 0, 2)
    fit.add_uniform_prior("C_O", 0.2, 1.0)
    posterior = fit.run("runs/atmosphere", n_live=100, n_eff=500, seed=42)

print(posterior.get_summary())
```

Reload either fit with `hr.load_posterior("runs/bare_surface")` or
`hr.load_posterior("runs/atmosphere")`.
