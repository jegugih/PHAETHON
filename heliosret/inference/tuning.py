""" numerical settings chosen before a retrieval (Retrieval.tune): the cheapest of candidate vertical grids and radiative
criteria with which the finished retrieval would still reweight to the reference model (Retrieval.make_reference) at a
target efficiency. L_ref: the reference model's likelihood; L_c: a candidate's; ESS / N: the effective sample size per
draw of an importance sampling (heliosret.inference.reweighting).
1. The pilot: a short nautilus run with the first candidate, <path>_pilot.
2. The reference model at n_draws equal-weight draws of the pilot's posterior, which reweights them to the reference
   posterior (<path>_pilot_reweighted.npz).
3. Each candidate's ln L_c at the same draws, in the order given: the ESS / N a retrieval run with L_c would give for
   the reference, 1 / (E_ref[r] E_ref[1 / r]) with r = L_ref / L_c and both means over the reweighted draws
   (Reweighting.calculate_candidate_efficiency), and the reference posterior mass where the candidate fails. Draws
   where the reference run failed are left out of these means (they count against the pilot's own ESS / N).
4. The candidate MARGIN places after the first that reaches the target is chosen (and tested too): slightly more
   conservative settings than the cheapest, because the forecast is from the pilot's posterior and for these data, and
   cannot see posterior mass the pilot missed. The model's own settings are the last candidate, kept if none reaches
   the target.
Posterior.validate checks the finished retrieval. """
import os
import json
import numpy as np

from .reweighting import run_reweighting

# candidates of an RCE dayside, cheapest first (2026-12-05 scan: all reweight above 99% for the L 98-59 c data); a
# prescribed dayside has no criterion
CANDIDATES = (dict(layers_per_decade=2.0, min_layers=10, criterion=1e-2),
              dict(layers_per_decade=3.0, min_layers=15, criterion=1e-3),
              dict(layers_per_decade=4.0, min_layers=20, criterion=1e-3))
NONCONVERGED_FACTOR = 10.0      # runs that stop above a candidate's criterion count up to this times it
TARGET_EFFICIENCY = 0.99        # forecast ESS / N a candidate has to reach
MARGIN = 1                      # candidates between the cheapest that reaches the target and the chosen one (0: the cheapest)
N_DRAWS = 100                   # draws of the pilot's posterior
PILOT_LIVE = 200                # nautilus live points of the pilot
PILOT_N_EFF = 500               # effective sample size at which the pilot stops
MIN_PILOT_EFFICIENCY = 0.5      # below this ESS / N of the pilot's draws for the reference, the forecasts are flagged


def find_grid_changes(model, changes):
    """ keeps settings that change this atmosphere, including the criterion only for RCE """
    if model is None or not model.gases:
        return {}
    rce = model.profile["type"] == "rce"
    return {name: value for name, value in changes.items()
            if (rce or name != "criterion") and model.arguments.get(name) != value}


def list_candidates(model, candidates=None, *, companion=None):
    """ returns the candidates as changes of the model, without repeats and ending with the model's own settings
    ({}); candidates: dicts of arguments of hr.Atmosphere, cheapest first (default CANDIDATES) """
    listed = []
    for changes in list(CANDIDATES if candidates is None else candidates) + [{}]:
        # Keep a candidate if it changes either atmosphere.
        applicable = find_grid_changes(model, changes)
        applicable.update(find_grid_changes(companion, changes))
        if applicable not in listed:
            listed.append(applicable)
    return listed


def make_candidate(retrieval, changes):
    """ applies the same trial settings to all atmospheres, leaving analytic models alone """
    nonconverged = retrieval.nonconverged
    if "criterion" in changes and not isinstance(nonconverged, str):
        nonconverged = NONCONVERGED_FACTOR * changes["criterion"]

    def change_grid(model):
        applicable = find_grid_changes(model, changes)
        return model.copy(**applicable) if applicable else model

    candidate = retrieval.copy(nonconverged=nonconverged)
    candidate.system.models = [change_grid(model) for model in retrieval.system.models]
    return candidate


def format_changes(changes):
    """ returns a candidate's changes in words """
    return ", ".join("{} {:g}".format(name, value) if isinstance(value, (int, float)) else "{} {}".format(name, value)
                     for name, value in changes.items()) or "the model's own settings"


def find_cheapest(tuning):
    """ returns the index of the first candidate that reaches the target, None if none does """
    if "cheapest" in tuning:
        return tuning["cheapest"]
    return tuning["chosen"] if tuning["candidates"][tuning["chosen"]]["reached"] else None     # tunings without margin


def format_tuning(tuning):
    """ returns the table of a tuning: per candidate tested its time per run, forecast ESS / N and lost mass """
    pilot, chosen, cheapest = tuning["pilot"], tuning["chosen"], find_cheapest(tuning)
    lines = ["pilot: {:.0f} likelihood calls; {} draws to the reference: ESS / N {:.4f}, k_hat {:.2f}; {} reference "
             "run(s) failed (left out of the forecasts)".format(
                 pilot["n_like"], tuning["n_draws"], pilot["efficiency"], pilot["pareto_k"], pilot.get("n_failed", 0)),
        "{:<58} {:>9} {:>19} {:>7}".format("candidate", "per run", "ESS / N (bootstrap)", "lost")]
    for number, row in enumerate(tuning["candidates"]):
        lines.append("{:<58} {:>7.2f} s {:>10.4f} +- {:.4f} {:>7.4f}{}".format(
            format_changes(row["changes"]), row["time_per_run"], row["efficiency"], row["efficiency_error"],
            row["lost"], "  <- chosen" if number == chosen else "  <- the cheapest at the target" if number == cheapest
            else ""))
    if cheapest is None:
        lines.append("no candidate reaches ESS / N {:g}: the model's own settings are kept (emission=\"post\" removes "
                     "the error of the k-distribution)".format(tuning["target"]))
    elif chosen > cheapest:
        lines.append("chosen: {} candidate(s) after the cheapest that reaches ESS / N {:g} (margin; margin=0 takes the "
                     "cheapest){}".format(chosen - cheapest, tuning["target"], "" if tuning["candidates"][chosen]["reached"]
                                          else "; its own forecast is below the target"))
    if pilot["efficiency"] < MIN_PILOT_EFFICIENCY:
        lines.append("the pilot's draws cover the reference posterior poorly: the forecasts rest on few of them")
    elif not pilot["pareto_k"] < pilot["pareto_k_threshold"]:
        lines.append("k_hat of the pilot's draws is above its threshold ({:.2f}): a few draws carry much of the "
                     "weight, so the forecasts are less certain than their errors (more n_draws settle it)".format(
                         pilot["pareto_k_threshold"]))
    return "\n".join(lines)


def tune_settings(retrieval, path, candidates=None, target=TARGET_EFFICIENCY, margin=MARGIN, n_draws=N_DRAWS, seed=1,
                  n_live=PILOT_LIVE, n_eff=PILOT_N_EFF, n_processes=1, resume=True, verbose=True, **pilot_options):
    """ returns the tuning of a retrieval (module docstring), a dict: target, margin, n_draws, seed, pilot (n_like, and
    ESS / N, k_hat and failed reference runs of its draws), candidates (those tested, each with changes, nonconverged,
    time_per_run [s], efficiency, efficiency_error, lost, reached), cheapest (the index of the first that reaches the
    target, None if none does) and chosen (the index of the chosen one, margin places after the cheapest).
    candidates: of list_candidates; n_live, n_eff, pilot_options: of the pilot's nautilus run (e.g. n_like_max) """
    candidates = list_candidates(retrieval.model, candidates, companion=retrieval.companion)
    # 1. the pilot, with the first candidate
    pilot, pilot_path = make_candidate(retrieval, candidates[0]), path + "_pilot"
    if verbose:
        print("tuning: pilot run with {}".format(format_changes(candidates[0])), flush=True)
    with pilot:
        pilot_posterior = pilot.run(pilot_path, n_live=n_live, seed=seed, n_processes=n_processes, resume=resume,
                                    verbose=False, config=dict(purpose="pilot of the tuning"), n_eff=n_eff,
                                    **pilot_options)
    # 2. the reference model at draws of the pilot's posterior
    if verbose:
        print("tuning: the reference model at {} draws of the pilot's posterior".format(n_draws), flush=True)
    reference, reweighted_path = retrieval.make_reference(), pilot_path + "_reweighted.npz"
    if not resume and os.path.exists(reweighted_path[:-len(".npz")] + "_partial.npz"):
        os.remove(reweighted_path[:-len(".npz")] + "_partial.npz")
    with reference:
        reweighting = run_reweighting(reference, pilot_path + "_posterior.npz", n_draws, seed=seed,
                                      out_path=reweighted_path, verbose=False)
        reweighting.save(reweighted_path)
    # 3. the candidates at the same draws, up to margin places after the first that reaches the target; the first
    # one's ln L is the pilot's
    rows, cheapest = [], None
    for number, changes in enumerate(candidates):
        candidate = make_candidate(retrieval, changes)
        if number == 0:
            log_l, runtime = reweighting.log_l, reweighting.retrieval_blobs["runtime"]
        else:
            with candidate:
                at_draws = run_reweighting(candidate, pilot_path + "_posterior.npz", n_draws, seed=seed, verbose=False)
            log_l, runtime = at_draws.log_l_reference, at_draws.blobs["runtime"]
        efficiency, lost = reweighting.calculate_candidate_efficiency(log_l)
        rows.append(dict(changes=changes, nonconverged=candidate.nonconverged,
                         time_per_run=float(np.nanmean(runtime)), efficiency=efficiency,
                         efficiency_error=reweighting.calculate_candidate_efficiency_error(log_l, seed=0),
                         lost=lost, reached=bool(efficiency >= target and lost <= 1.0 - target)))
        if verbose:
            print("tuning: {}: ESS / N {:.4f}, {:.2f} s per run".format(format_changes(changes), efficiency,
                                                                       rows[-1]["time_per_run"]), flush=True)
        if cheapest is None and rows[-1]["reached"]:
            cheapest = number
        if cheapest is not None and number >= cheapest + margin:
            break
    return dict(target=target, margin=margin, n_draws=n_draws, seed=seed, candidates=rows, cheapest=cheapest,
                chosen=len(rows) - 1,
                pilot=dict(n_like=float(pilot_posterior.n_like), efficiency=float(reweighting.efficiency),
                           n_failed=int(reweighting.n_failed), pareto_k=float(reweighting.pareto_k),
                           pareto_k_threshold=float(reweighting.pareto_k_threshold)))


def read_tuning(path):
    """ returns the tuning saved at <path>_tuning.json (with setup and tuned_setup, the retrieval's set-up before and
    after), None without one """
    if not os.path.exists(path + "_tuning.json"):
        return None
    with open(path + "_tuning.json") as file:
        return json.load(file)
