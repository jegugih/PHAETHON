""" spectra and vertical profiles for equal-weight draws """
import os
import numpy as np

from ..engines.errors import NUMERICAL_ERRORS


N_DRAWS = 200                   # posterior draws of calculate_draws
REPORT_EVERY = 25               # draws between progress lines


def extract_draw(model):
    """ returns what calculate_draws keeps of a forward Model, as arrays of their own: T_surface, the spectra
    (<kind>_wavelength, <kind>_depth), the band depths (<kind>_bands) and the profile (pressure, temperature,
    convective) """
    draw = dict(T_surface=float(model.T_surface))
    for kind in ("eclipse", "transit"):
        spectrum = getattr(model, kind + "_spectrum", None)
        if spectrum is not None:
            draw[kind + "_wavelength"], draw[kind + "_depth"] = (np.array(values, float) for values in spectrum)
        if getattr(model, kind, None) is not None:
            draw[kind + "_bands"] = np.array(getattr(model, kind), float)
    for name in ("pressure", "temperature", "convective"):
        values = getattr(model, name)
        if values is not None:
            draw[name] = np.array(values, float)
    return draw


def calculate_draws(posterior, n_draws=None, seed=0, verbose=True, *, planet=None):
    """ returns the model at n_draws equal-weight posterior draws, as a dict """
    if posterior.retrieval is None:
        raise ValueError("the spectra of posterior draws need the retrieval: load_posterior(path, retrieval)")
    if n_draws is not None and n_draws < 1:
        raise ValueError("n_draws must be positive")
    # Separate the two planets' wavelength and pressure grids in the cache.
    selection = ""
    if planet is not None:
        index = posterior.retrieval.find_planet_index(planet)
        selection = ("primary", "companion")[index]
    suffix = f"_{selection}_draws.npz" if selection else "_draws.npz"
    draws_path = None if posterior.path is None else posterior.path + suffix
    if draws_path is not None and os.path.exists(draws_path):
        with np.load(draws_path) as saved:
            same_run = "key" in saved.files and str(saved["key"]) == posterior.make_key()
            if same_run and (n_draws is None or
                             (int(saved["n_draws"]) == n_draws and int(saved["seed"]) == seed)):
                return {name: saved[name] for name in saved.files}
    n_draws = N_DRAWS if n_draws is None else n_draws
    indices = posterior.draw_indices(n_draws, seed)
    # per draw only what is kept: a Model holds HELIOS's Result and the limbs' atmosphere
    rows = []
    for count, index in enumerate(indices):
        try:
            model = posterior.retrieval.calculate_model(posterior.get_sample(index), planet=planet)
            rows.append({} if model is None else extract_draw(model))
        except NUMERICAL_ERRORS:
            rows.append({})
        if verbose and (count + 1) % REPORT_EVERY == 0:
            print("{} / {} posterior draws".format(count + 1, n_draws), flush=True)
    draws = dict(index=indices, n_draws=n_draws, seed=seed, n_samples=len(posterior.theta), key=posterior.make_key(),
                 T_surface=np.array([row.get("T_surface", np.nan) for row in rows]))
    # the spectra, one wavelength grid for all draws, and the band depths
    for kind in ("eclipse", "transit"):
        first = next((row for row in rows if kind + "_depth" in row), None)
        if first is not None:
            draws[kind + "_wavelength"] = first[kind + "_wavelength"]
        for name in (kind + "_depth", kind + "_bands"):
            first = next((row[name] for row in rows if name in row), None)
            if first is not None:
                draws[name] = np.array([row.get(name, np.full(len(first), np.nan)) for row in rows])
    # the profiles: as many layers as the deepest grid
    n_layers = max([len(row["pressure"]) for row in rows if "pressure" in row] + [0])
    for name in ("pressure", "temperature", "convective") if n_layers else ():
        table = np.full((n_draws, n_layers), np.nan)
        for line, row in zip(table, rows):
            if name in row:
                line[:len(row[name])] = row[name]
        draws[name] = table
    if draws_path is not None:
        np.savez(draws_path, **draws)
    return draws
