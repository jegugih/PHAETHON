"""Prior descriptors shared by setup, sampling and saved posterior readers."""
import numpy as np
import scipy.stats


def make_distribution(prior):
    """ returns the nautilus distribution of a prior: bounds (lo, hi) of a uniform prior, else a scipy.stats one """
    if not prior:
        raise ValueError("expected a prior descriptor")
    kind = prior[0]
    if kind in ("uniform", "normal", "truncnorm", "beta"):
        args = np.asarray(prior[1:], float)
        if args.shape != ((4,) if kind == "truncnorm" else (2,)):
            raise ValueError("wrong number of arguments for {}".format(kind))
        if not np.isfinite(args[:2]).all():
            raise ValueError("prior parameters must be finite")
        if kind in ("uniform", "truncnorm") and not args[-2] < args[-1]:
            raise ValueError("prior bounds must increase")
        if kind in ("normal", "truncnorm") and args[1] <= 0:
            raise ValueError("standard deviation must be positive")
        if kind == "beta" and (args <= 0).any():
            raise ValueError("beta shape parameters must be positive")
    if kind == "uniform":
        return (float(prior[1]), float(prior[2]))
    if kind == "normal":
        return scipy.stats.norm(*args)
    if kind == "truncnorm":
        mu, sd, lo, hi = (float(p) for p in prior[1:])
        return scipy.stats.truncnorm((lo - mu) / sd, (hi - mu) / sd, loc=mu, scale=sd)
    if kind == "beta":
        return scipy.stats.beta(float(prior[1]), float(prior[2]))
    if kind == "histogram":
        return scipy.stats.rv_histogram((np.asarray(prior[1], float), np.asarray(prior[2], float)))
    if kind == "scipy":
        return getattr(scipy.stats, prior[1])(*prior[2], **prior[3])
    raise ValueError("unknown prior {}".format(prior))


def convert_to_prior(prior):
    """ returns a prior as a tuple (module docstring): a tuple or list as it is, a frozen scipy.stats distribution by
    its name and arguments """
    if isinstance(prior, (tuple, list)):
        make_distribution(prior)
        return tuple(prior)
    if hasattr(prior, "dist") and hasattr(prior, "args"):
        return ("scipy", prior.dist.name, list(prior.args), dict(prior.kwds))
    raise ValueError("a prior is a tuple such as ('uniform', low, high) or a frozen scipy.stats distribution, "
                     "not {}".format(prior))


def format_prior(prior):
    """ returns a prior in words, e.g. normal(3415, 60) on [3295, 3535] """
    kind, arguments = prior[0], prior[1:]
    if kind == "truncnorm":
        return "normal({:.6g}, {:.6g}) on [{:.6g}, {:.6g}]".format(*arguments)
    if kind == "histogram":
        return "histogram on [{:.6g}, {:.6g}]".format(arguments[1][0], arguments[1][-1])
    if kind == "scipy":
        return "{}({})".format(arguments[0], ", ".join(["{:.6g}".format(a) for a in arguments[1]] + [
            "{}={:.6g}".format(key, value) for key, value in arguments[2].items()]))
    return "{}({})".format(kind, ", ".join("{:.6g}".format(a) for a in arguments))
