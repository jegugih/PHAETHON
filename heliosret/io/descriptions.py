""" rebuilds model and retrieval configurations from their saved descriptions """
from ..inference.priors import convert_to_prior
from ..models.atmosphere import Atmosphere
from ..models.bare_rock import BareRock
from ..observations.dataset import Dataset
from .legacy import LEGACY_DEPTH, LegacyTransit


MODELS = {"Atmosphere": Atmosphere, "BareRock": BareRock}


def make_model(description):
    """ returns the model of a description (Planet.get_description); an Atmosphere saved before overlap existed
    (2026-12-16) gets "interpolation", the random overlap of its run """
    arguments = dict(description["arguments"])
    if description["model"] == "Atmosphere":
        arguments.setdefault("overlap", "interpolation")
        # Older hybrid posterior files replaced the free gases after equilibrium.
        chemistry = arguments.get("equilibrium")
        if chemistry and chemistry.get("free_gases") and "element_budget" not in chemistry:
            arguments["equilibrium"] = dict(chemistry, element_budget=False)
    return MODELS[description["model"]](**arguments)


def make_retrieval(description):
    """ returns the Retrieval of a description (Retrieval.get_description) """
    from ..retrieval import Retrieval

    companion = make_model(description["companion"]) if "companion" in description else None
    if companion is None and (LEGACY_DEPTH in description["priors"] or LEGACY_DEPTH in description["values"]):
        companion = LegacyTransit()
    retrieval = Retrieval(make_model(description["model"]),
                          [Dataset.from_description(dataset) for dataset in description["data"]],
                          description["nonconverged"],
                          companion=companion, planet_names=description.get("planet_names"),
                          eclipse_planet=description.get("eclipse_planet"))
    retrieval.priors = {name: convert_to_prior(prior) for name, prior in description["priors"].items()}
    retrieval.values = dict(description["values"])
    retrieval.composition = description["composition"]
    retrieval.companion_composition = description.get("companion_composition")
    return retrieval
