""" warm starts of the dayside runs (Helios.run(start=)): the converged profile of the nearest earlier run, by distance
in the HELIOS inputs that set the dayside (log partial pressures, log surface pressure, surface albedo, orbital
distance, log k of the f formula), each divided by its standard deviation over the stored runs. The inputs, not the
sampled parameters, so the distance does not depend on how a retrieval parameterizes them or on its priors; the
cutoff is on the root-mean-square difference per input, so it does not depend on the number of gases """
import types
import numpy as np

MAX_DISTANCE = 0.4      # warm start only from a stored run closer than this (rms over the inputs, in standard
                        # deviations; tested as 1.0 Euclidean over 6 parameters, L 98-59 c)
MIN_STORED = 20         # cold starts until this many runs are stored (the standard deviations need them)
CAPACITY = 20000        # stored runs; beyond this, the oldest are replaced
RESCALE_EVERY = 100     # stored runs between updates of the standard deviations
P_FLOOR = 1e-9          # bar; partial pressures below this count as absent (floor of their logarithm)


def convert_run_options_to_vector(run_options, gases):
    """ returns the HELIOS inputs of a run (Forward.make_run_options) as the lookup vector: log10 partial pressure of
    each gas [bar], log10 surface pressure [bar], surface albedo, orbital distance [AU], log10 k """
    if "chemistry" in run_options:
        chemistry = run_options["chemistry"]
        return np.array([np.log10(chemistry["metallicity"]), chemistry["c_to_o"],
                         np.log10(run_options["boa_pressure"] * 1e-6), run_options["surface_albedo"],
                         run_options["orbital_distance"], run_options.get("f_factor", 0.),
                         run_options.get("surface_gravity", 0.)])
    if "partial_pressures" in run_options:
        p = {g: float(v) for g, v in run_options["partial_pressures"].items()}
        p_surface = sum(p.values())
    else:
        p_surface = float(run_options["boa_pressure"]) * 1e-6
        given = {g: v for g, v in run_options["vmr"].items() if not isinstance(v, str)}
        x = dict(given, **{g: 1.0 - sum(given.values()) for g, v in run_options["vmr"].items() if isinstance(v, str)})
        p = {g: v * p_surface for g, v in x.items()}
    return np.array([np.log10(max(p.get(g, 0.0), P_FLOOR)) for g in gases]
                    + [np.log10(p_surface), float(run_options["surface_albedo"]),
                       float(run_options["orbital_distance"]),
                       np.log10(float(run_options["f_approximation_constant_k"]))]
                    + ([run_options["f_factor"]] if "f_factor" in run_options else []))


class WarmStarts:
    """ converged dayside profiles of earlier runs, to start each run from the nearest """

    def __init__(self, max_distance=MAX_DISTANCE, min_stored=MIN_STORED, capacity=CAPACITY):
        self.max_distance, self.min_stored, self.capacity = float(max_distance), int(min_stored), int(capacity)
        self.points = None                      # lookup vectors of the stored runs (capacity, inputs)
        self.profiles = [None] * self.capacity  # start fields of the stored runs
        self.n_stored = 0                       # runs stored so far, replaced ones included
        self.std = None
        self.n_warm = self.n_cold = self.n_failed = 0

    def find_start(self, inputs):
        """ returns the start fields (p_lay, T_lay, T_surface, convective, f_factor) of the nearest stored run within
        max_distance of the lookup vector inputs, or None """
        n = min(self.n_stored, self.capacity)
        if n < self.min_stored:
            self.n_cold += 1
            return None
        distance2 = (((self.points[:n] - inputs) / self.std) ** 2).mean(axis=1)
        nearest = int(np.argmin(distance2))
        if distance2[nearest] > self.max_distance ** 2:
            self.n_cold += 1
            return None
        self.n_warm += 1
        return self.profiles[nearest]

    def record_run(self, inputs, result):
        """ counts a failed warm start (the API then ran cold) and stores the profile of a converged Result """
        if result.start == "cold after a failed warm start":
            self.n_failed += 1
        if not result.converged:
            return
        if self.points is None:
            self.points = np.empty((self.capacity, len(inputs)))
        slot = self.n_stored % self.capacity
        self.points[slot] = inputs
        if hasattr(result, "restart_state"):
            self.profiles[slot] = result.restart_state()
        else:  # older HELIOS results
            self.profiles[slot] = types.SimpleNamespace(
                p_lay=result.p_lay, T_lay=result.T_lay, T_surface=result.T_surface,
                zones=getattr(result, "zones", None), convective=result.convective, f_factor=result.f_factor)
        self.n_stored += 1
        # standard deviations of the stored runs: at the first use, then every RESCALE_EVERY runs
        n = min(self.n_stored, self.capacity)
        if n >= self.min_stored and (self.std is None or self.n_stored % RESCALE_EVERY == 0):
            std = self.points[:n].std(axis=0)
            self.std = np.where(std > 0, std, 1.0)

    def get_summary(self):
        """ returns the counts of warm, cold and failed starts and of the stored runs """
        return "warm starts: {} warm, {} cold, {} failed (then cold), {} stored".format(
            self.n_warm, self.n_cold, self.n_failed, min(self.n_stored, self.capacity))
