""" PHAETHON: retrievals with HELIOS (HELIOS-EOS) radiative-convective dayside columns as the forward model, HELIOS-EOS
transmission of the same T-P profile and composition, and nautilus. HELIOS is found at $HELIOS_DIR (default
~/helios_eos).

    import heliosret as hr
    model = hr.Atmosphere(star=..., gases=["N2", "CO2"], R_star=0.3155, T_eff=3415, Rp_Rs=0.04, a_Rs=21.9, M_p=2.0)
    retrieval = hr.Retrieval(model, hr.Dataset.from_file("eclipse", "depths.txt"))
    retrieval.add_dirichlet_prior()
    retrieval.add_uniform_prior("log_p_surf", -5, 2)
    posterior = retrieval.run("runs/planet")
    print(posterior.get_summary())
"""
import os

HELIOS_DIR = os.path.abspath(os.path.expanduser(os.environ.get("HELIOS_DIR", "~/helios_eos")))

from .data import Band, Dataset, MultiplanetTransit, JointTransit       # noqa: E402, F401
from .models import Atmosphere, BareRock                                # noqa: E402, F401
from .retrieval import Retrieval                                        # noqa: E402, F401
from .posterior import Posterior, load_posterior                        # noqa: E402, F401
from .reweighting import run_reweighting                                # noqa: E402, F401
from . import plot, tuning                                              # noqa: E402, F401
