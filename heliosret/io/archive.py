"""Checkpoint compatibility and the public posterior NPZ format."""
import json
import os

import numpy as np


def convert_to_json(value):
    """ returns a numpy scalar or array as a number or list, for json.dumps """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("{} is not JSON serializable".format(type(value).__name__))


def get_comparable_setup(description):
    """ normalizes constructor spellings without changing the names or order of sample columns """
    from ..parameters.surface import resolve_surface_values
    setup = dict(description)
    for key in ("model", "companion"):
        model = setup.get(key)
        if isinstance(model, dict) and "arguments" in model:
            setup[key] = dict(model, arguments=resolve_surface_values(model["arguments"]))
    return setup


def claim_checkpoints(path, description, resume):
    """ writes the set-up of the run to <path>_setup.json; refuses to continue the checkpoints of another set-up,
    of the same priors in another order, or without a set-up file (a run made before the API): nautilus keeps
    points of the unit cube and would map them with this run's priors, by their position. resume False removes
    the checkpoints """
    checkpoint_path, setup_path = path + ".h5", path + "_setup.json"
    advice = "choose another path, or run with resume=False to start over"
    setup = json.loads(json.dumps(description, default=convert_to_json))
    if os.path.exists(checkpoint_path) and not resume:
        # starting over: the old checkpoints must not outlive their set-up file
        os.remove(checkpoint_path)
    elif os.path.exists(checkpoint_path):
        if not os.path.exists(setup_path):
            raise ValueError("{0}.h5 has no set-up file ({0}_setup.json), so its checkpoints cannot be told from "
                             "this run's: {1}".format(path, advice))
        with open(setup_path) as file:
            saved = json.load(file)
        if get_comparable_setup(saved) != get_comparable_setup(setup):
            raise ValueError("{0}.h5 holds the checkpoints of another set-up ({0}_setup.json): {1}".format(
                path, advice))
        # dictionaries are equal in any order of their keys
        if list(saved["priors"]) != list(setup["priors"]):
            raise ValueError("{0}.h5 holds the checkpoints of the same priors in another order ({1}, now {2}): "
                             "{3}".format(path, ", ".join(saved["priors"]), ", ".join(setup["priors"]), advice))
    with open(setup_path + ".tmp", "w") as file:
        json.dump(setup, file)
    os.replace(setup_path + ".tmp", setup_path)


def save_samples(parameters, log_prior_acceptance, sampler, path, config=None, description=None):
    """ writes the posterior (points, log weights, ln L, blobs), the evidence (the sampler's ln Z -
    log_prior_acceptance), the configuration and the description of the Retrieval to path (.npz) """
    points, log_w, log_l, blobs = sampler.posterior(return_as_dict=True, return_blobs=True)
    arrays = {"param_" + k: v for k, v in points.items()}
    arrays.update({"blob_" + k: blobs[k] for k in blobs.dtype.names})
    if log_prior_acceptance:
        arrays["log_prior_acceptance"] = log_prior_acceptance
    if description is not None:
        arrays["description"] = json.dumps(description, default=convert_to_json)
    np.savez(path, log_w=log_w, log_l=log_l, log_z=sampler.log_z - log_prior_acceptance, n_like=sampler.n_like,
             n_eff=sampler.n_eff, names=np.array(list(parameters)),
             wall_time=getattr(sampler, "wall_time", np.nan),
             priors=json.dumps(parameters, default=convert_to_json),
             config=json.dumps(config or {}, default=str), **arrays)
