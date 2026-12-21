""" tuning, checkpoint management and sampling """
import json
import os
from .sampler import PosteriorSampler
from .workers import HeliosPool
from ..io.archive import convert_to_json, get_comparable_setup
from ..engines.errors import NUMERICAL_ERRORS


N_LIVE = 1000                   # nautilus live points


def tune(retrieval, path, resume=True, verbose=True, **options):
    """ selects numerical settings from the pilot run or its saved result """
    from . import tuning as tuning_module
    if not any(planet.model.gases for planet in retrieval.list_planets()):
        if verbose:
            print("tuning: a bare rock is analytic, there is nothing to tune", flush=True)
        return None
    retrieval.check()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    setup = json.loads(json.dumps(retrieval.get_description(), default=convert_to_json))
    tuning = tuning_module.read_tuning(path) if resume else None
    if tuning is not None and get_comparable_setup(setup) not in (
            get_comparable_setup(tuning["setup"]), get_comparable_setup(tuning["tuned_setup"])):
        raise ValueError("{0}_tuning.json holds the tuning of another set-up: choose another path, or tune with "
                         "resume=False".format(path))
    if tuning is None:
        tuning = tuning_module.tune_settings(retrieval, path, resume=resume, verbose=verbose, **options)
        chosen = tuning["candidates"][tuning["chosen"]]
        tuned = tuning_module.make_candidate(retrieval, chosen["changes"])
        tuning.update(setup=setup, tuned_setup=tuned.get_description())
        with open(path + "_tuning.json.tmp", "w") as file:
            json.dump(tuning, file, default=convert_to_json)
        os.replace(path + "_tuning.json.tmp", path + "_tuning.json")
        tuning = tuning_module.read_tuning(path)
    if get_comparable_setup(setup) != get_comparable_setup(tuning["tuned_setup"]):
        chosen = tuning["candidates"][tuning["chosen"]]
        retrieval._drop_engine()
        tuned = tuning_module.make_candidate(retrieval, chosen["changes"])
        retrieval.system.models = list(tuned.system.models)
        retrieval.nonconverged = chosen["nonconverged"]
    if verbose:
        print(tuning_module.format_tuning(tuning), flush=True)
    return tuning


def run(retrieval, path, n_live=N_LIVE, seed=None, n_processes=1, resume=True, verbose=True, config=None, tune=False,
        validate=False, **run_options):
    """ samples the posterior with nautilus and returns the Posterior """
    from ..posterior import load_posterior
    from ..retrieval import make_sampler
    retrieval.check()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if tune:
        pilot = {} if tune is True else dict(tune)
        pilot.setdefault("n_processes", n_processes)
        retrieval.tune(path, resume=resume, verbose=verbose, **pilot)
    if verbose:
        print(retrieval.get_summary(), flush=True)
    description = retrieval.get_description()
    retrieval._claim_checkpoints(path, description, resume)
    log_prior_acceptance = retrieval.log_prior_acceptance
    if n_processes > 1:
        eclipse, transit = retrieval.eclipse, retrieval.transit
        sampler = PosteriorSampler(retrieval.priors, nonconverged=retrieval.nonconverged,
                                   n_eclipse=0 if eclipse is None else len(eclipse),
                                   n_transit=0 if transit is None else len(transit),
                                   log_prior_acceptance=log_prior_acceptance, planet_names=retrieval.planet_names)
        pool = HeliosPool(n_processes, make_sampler, description=description)
    else:
        pool, sampler = None, retrieval.sampler
        # the parameters and stage of the call under way, to find a call that hangs
        retrieval.forward.trace_path = path + ".current.json"
        retrieval._try_forward(verbose)
    try:
        nautilus_sampler = sampler.sample(path + ".h5", n_live=n_live, pool=pool, seed=seed, resume=resume,
                                          verbose=verbose, **run_options)
    finally:
        if pool is not None:
            pool.close()
    sampler.save(nautilus_sampler, path + "_posterior.npz", config=config, description=description)
    posterior = load_posterior(path, retrieval=retrieval)
    if verbose:
        print("ln Z = {:.2f}, {:.0f} likelihood calls, {:.0f} s; written {}_posterior.npz".format(
            posterior.log_z, posterior.n_like, posterior.wall_time, path), flush=True)
        if sampler.failures:
            print("{} forward models failed (ln L = -inf), e.g. {}".format(len(sampler.failures),
                                                                           sampler.failures[0]), flush=True)
    if validate:
        options = {} if validate is True else validate if isinstance(validate, dict) else dict(n_draws=validate)
        posterior.validate(verbose=verbose, **options)
    return posterior


def try_forward(retrieval, verbose):
    """ runs the forward model once, at the prior medians """
    forward = retrieval.forward
    warm_starts = getattr(forward, "warm_starts", None)
    forward.warm_starts = None
    try:
        forward(retrieval.find_prior_medians())
    except (KeyError, TypeError, AttributeError) as error:
        raise RuntimeError("the forward model cannot run with this set-up: {!r}".format(error)) from error
    except NUMERICAL_ERRORS as error:
        if verbose:
            print("note: the forward model fails at the prior medians ({}); such points get ln L = "
                  "-inf".format(repr(error)[:200]), flush=True)
    finally:
        forward.warm_starts = warm_starts
