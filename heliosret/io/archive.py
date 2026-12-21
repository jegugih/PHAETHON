""" saves and restores posterior samples and checks checkpoint ownership """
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


def load_posterior(path, retrieval=None):
    """ returns the Posterior of a run: path is the one given to Retrieval.run (or its <path>_posterior.npz).
    retrieval: the Retrieval that was run; default: rebuilt from the description saved with the run """
    from ..inference.priors import convert_to_prior
    from ..inference.reweighting import load_reweighting
    from ..inference.tuning import read_tuning
    from ..posterior import Posterior
    from .descriptions import make_retrieval

    file_path = path if path.endswith(".npz") else path + "_posterior.npz"
    path = file_path[:-len("_posterior.npz")] if file_path.endswith("_posterior.npz") else file_path[:-len(".npz")]
    with np.load(file_path) as saved:
        names = [str(name) for name in saved["names"]]
        description = json.loads(str(saved["description"])) if "description" in saved.files else None
        if retrieval is None and description is not None:
            retrieval = make_retrieval(description)
        priors = {name: convert_to_prior(prior) for name, prior in json.loads(str(saved["priors"])).items()}
        config = json.loads(str(saved["config"])) if "config" in saved.files else {}
        posterior = Posterior(
            names, np.array([saved["param_" + name] for name in names]).T, saved["log_w"], saved["log_l"], saved["log_z"],
            {key[len("blob_"):]: saved[key] for key in saved.files if key.startswith("blob_")}, priors,
            float(saved["n_like"]), float(saved["n_eff"]), float(saved["wall_time"]), retrieval, path, config)
    # the tuning of this set-up, and a validation of these samples
    tuning = read_tuning(path)
    if tuning is not None and description is not None and tuning["tuned_setup"] == description:
        posterior.tuning = tuning
    if os.path.exists(path + "_validation.npz"):
        validation = load_reweighting(path + "_validation.npz")
        if (validation.names == posterior.names and float(validation.log_z) == posterior.log_z
                and validation.indices.size and validation.indices.min() >= 0
                and validation.indices.max() < len(posterior.theta)
                and np.array_equal(validation.theta, posterior.theta[validation.indices])
                and np.array_equal(validation.log_l, posterior.log_l[validation.indices])):
            posterior.validation = validation
    return posterior
