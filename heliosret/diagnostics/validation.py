""" posterior validation against a reference calculation """
import os
import numpy as np

from ..inference.reweighting import draw_posterior_indices, load_reweighting, make_reweighting_key, run_reweighting


N_VALIDATION = 300              # posterior draws of validate: ln Z error ~ ((1 - eff) / (eff N))^1/2, eff = ESS / N


def validate(posterior, n_draws=N_VALIDATION, seed=1, reference=None, verbose=True):
    """ reweights posterior samples against the reference model, reusing matching results """
    if posterior.retrieval is None or posterior.path is None:
        raise ValueError("the validation needs the retrieval and the run's files: load_posterior(path)")
    # Accessing Retrieval.sampler would allocate a CUDA engine before checking the cache.
    if reference is None or isinstance(reference, dict):
        reference = posterior.retrieval.make_reference(**(reference or {}))
    if reference is None:
        if verbose:
            print("validation: a bare rock is analytic, there is nothing to validate", flush=True)
        return None
    validation_path = posterior.path + "_validation.npz"
    indices = draw_posterior_indices(posterior.log_w, n_draws, seed)
    key = make_reweighting_key(reference, posterior.theta[indices], posterior.log_l[indices])
    saved = load_reweighting(validation_path) if os.path.exists(validation_path) else None
    if (saved is not None and saved.key == key and saved.names == posterior.names
            and np.array_equal(saved.indices, indices) and float(saved.log_z) == posterior.log_z):
        posterior.validation = saved
    else:
        # one engine on the GPU at a time: the retrieval's is built again when it is needed
        posterior.retrieval.close()
        try:
            posterior.validation = run_reweighting(
                reference, posterior.path + "_posterior.npz", n_draws, seed=seed,
                out_path=validation_path, verbose=verbose)
        except RuntimeError as error:
            failures = reference.sampler.failures
            raise RuntimeError("{}{}".format(error, "; the first failure: {}".format(failures[0][1])
                                             if failures else "")) from error
        finally:
            reference.close()
        posterior.validation.save(validation_path)
    if verbose:
        print("validation against the reference model:\n" + posterior.validation.get_summary(), flush=True)
        if not posterior.validation.pareto_k < posterior.validation.pareto_k_threshold:
            print("k_hat is above its threshold: the reference posterior is not covered well, rerun with finer "
                  "settings", flush=True)
    return posterior.validation
