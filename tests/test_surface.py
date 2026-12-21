"""Check wavelength-dependent surface retrievals and earlier parameter spellings."""
import json
from pathlib import Path

import numpy as np

import heliosret as hr
from heliosret.engines.atmosphere import Forward
from heliosret.io.archive import claim_checkpoints
from heliosret.parameters.definitions import make_label
from heliosret.io.descriptions import make_retrieval
from tests.test_multiplanet import PlanetFixture


class SurfaceTests(PlanetFixture):
    def setUp(self):
        super().setUp()
        self.eclipse = hr.Dataset.from_bins("eclipse", [2.8, 3.8, 4.8], [3.2, 4.2, 5.2],
                                            [10., 20., 30.], [10., 10., 10.])

    def test_sampled_cutoff_matches_separate_surfaces(self):
        model = hr.BareRock(**self.opts)
        with hr.Retrieval(model, self.eclipse) as fit:
            fit.add_uniform_prior("A_sw", 0., 1.)
            fit.add_uniform_prior("sw_cutoff_um", 3., 5.)
            fit.add_uniform_prior("f_beam", 0., 1.)
            fit.check()
            self.assertEqual(list(fit.priors), ["A_sw", "sw_cutoff_um", "f_beam"])
            for cutoff, fraction in ((3.5, 1 / 3), (4.5, 2 / 3), (3.5, 1 / 3)):
                theta = dict(A_sw=.6, sw_cutoff_um=cutoff, f_beam=.2)
                kept = fit.calculate_model(theta)
                direct = fit.forward(theta)
                self.assertAlmostEqual(fit.calculate_bond_albedo(theta), .6 * fraction)
                with model.copy(**theta) as fixed:
                    reference = fixed.calculate_spectra(eclipse=self.eclipse)
                np.testing.assert_allclose(direct.eclipse, reference.eclipse)
                np.testing.assert_allclose(kept.eclipse_spectrum, reference.eclipse_spectrum)
                self.assertAlmostEqual(direct.T_surface, reference.T_surface)
            self.assertIsNone(model.sw_cutoff_um)

    def test_sampled_cutoff_balances_heating_and_cooling(self):
        with hr.Retrieval(hr.BareRock(**self.opts), self.eclipse) as fit:
            forward = fit.forward
            theta = dict(A_sw=.8, sw_cutoff_um=4.5, f_beam=.25)
            mu, _ = forward.make_disk_quadrature(theta)
            temperature = forward.calculate_temperatures(theta, mu)
            # Independent blackbody integral in x = hc / (wavelength kT).
            from scipy.integrate import quad
            from scipy.constants import c, h, k
            x = h * c / (k * temperature * theta["sw_cutoff_um"] * 1.e-6)
            thermal = np.array([quad(lambda z: z ** 3 / np.expm1(z), low, 100.)[0] for low in x])
            thermal *= 15. / np.pi ** 4
            emitted = temperature ** 4 * (1 - .8 * thermal)
            absorbed = 4 * mu * fit.get_value("T_eq0") ** 4 * (1 - .8 * 2 / 3)
            np.testing.assert_allclose(emitted, absorbed, rtol=5.e-5)

    def test_table_never_reused_for_different_cutoff(self):
        model = hr.BareRock(**self.opts, sw_cutoff_um=3.2, A_sw=.4, band_table=(20., 2000., 5.))
        with hr.Retrieval(model, self.eclipse) as fit:
            forward = fit.forward
            fit.fix("sw_cutoff_um", 4.6)
            changed = forward({})
            np.testing.assert_allclose(changed.eclipse, forward({}, keep=True).eclipse)
            fit.add_uniform_prior("sw_cutoff_um", 3., 5.)
            theta = dict(sw_cutoff_um=np.array([3.7, 4.6, 3.7]))
            likelihood = fit.sampler.calculate_loglike_batch(theta)[0]
            scalar = [fit.calculate_loglike(dict(sw_cutoff_um=x)) for x in theta["sw_cutoff_um"]]
            np.testing.assert_allclose(likelihood, scalar)
            self.assertNotEqual(likelihood[0], likelihood[1])

    def test_previous_names_and_saved_fits(self):
        model = hr.BareRock(**self.opts, A_s=.1, albedo_cutoff_um=3.5)
        self.assertNotIn("A_s", model.values)
        self.assertEqual(model.values["A_sw"], .1)
        self.assertEqual(model.sw_cutoff_um, 3.5)
        self.assertEqual(model.copy(A_sw=.3, sw_cutoff_um=4.).get_value("A_s"), .3)
        self.assertEqual(make_label("A_s"), make_label("A_sw"))
        with hr.Retrieval(model, self.eclipse) as fit:
            fit.add_uniform_prior("A_s", 0., 1.)
            description = json.loads(json.dumps(fit.get_description()))
            with make_retrieval(description) as loaded:
                loaded.check()
                self.assertEqual(loaded.get_description(), description)
                self.assertEqual(list(loaded.priors), ["A_s"])
                old = loaded.calculate_loglike(dict(A_s=.4))
                self.assertEqual(old, fit.calculate_loglike(dict(A_sw=.4)))
                self.assertNotEqual(old, fit.calculate_loglike(dict(A_sw=.1)))

    def test_legacy_checkpoint_with_default_cutoff(self):
        path = str(self.folder / "fit")
        with hr.Retrieval(hr.BareRock(**self.opts), self.eclipse) as fit:
            fit.add_uniform_prior("A_s", 0., 1.)
            legacy = fit.get_description()
            args = legacy["model"]["arguments"]
            args["albedo_cutoff_um"] = args.pop("sw_cutoff_um")
            claim_checkpoints(path, legacy, resume=False)
            Path(path + ".h5").touch()
            claim_checkpoints(path, fit.get_description(), resume=True)
            # The sampler checkpoints depend on the exact sample column names.
            changed = fit.get_description()
            changed["priors"]["A_sw"] = changed["priors"].pop("A_s")
            with self.assertRaisesRegex(ValueError, "another set-up"):
                claim_checkpoints(path, changed, resume=True)

    def test_atmosphere_and_planet_prefixes(self):
        planet = self.make_atmosphere(A_s=.1, albedo_cutoff_um=3.)
        self.assertEqual(planet.make_helios_settings()["surface_albedo_cutoff"], 3.)
        forward = Forward.__new__(Forward)
        forward.fixed = planet.make_fixed()
        self.assertEqual(forward.get_parameter({"A_sw": .3}, "A_s"), .3)
        self.assertEqual(forward.get_parameter({"A_s": .4}, "A_sw"), .4)
        models = {"hot": hr.BareRock(**self.opts), "cool": hr.BareRock(**self.opts)}
        with hr.Retrieval(models=models, data=[self.data, self.eclipse], eclipse_planet="cool") as fit:
            fit.add_uniform_prior("hot_A_s", 0., 1.)
            fit.add_uniform_prior("cool_A_sw", 0., 1.)
            fit.add_uniform_prior("cool_sw_cutoff_um", 3., 4.)
            fit.check()
            self.assertAlmostEqual(fit.calculate_bond_albedo(fit.find_prior_medians(), planet="cool"), 1 / 6)
            with self.assertRaisesRegex(ValueError, "cool_A_sw"):
                fit.add_uniform_prior("cool_A_s", 0., 1.)

    def test_invalid_cutoffs_and_ambiguous_names(self):
        for cutoff in (0., -1., np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "sw_cutoff_um"):
                hr.BareRock(**self.opts, sw_cutoff_um=cutoff)
        with self.assertRaisesRegex(ValueError, "A_sw"):
            hr.BareRock(**self.opts, A_s=.1, A_sw=.3)
        with self.assertRaisesRegex(ValueError, "sw_cutoff_um"):
            hr.BareRock(**self.opts, albedo_cutoff_um=1., sw_cutoff_um=3.)
        with hr.Retrieval(hr.BareRock(**self.opts), self.eclipse) as fit:
            with self.assertRaisesRegex(ValueError, "sw_cutoff_um"):
                fit.fix("sw_cutoff_um", -1.)
            fit.add_uniform_prior("sw_cutoff_um", 1., 5.)
            self.assertEqual(fit.calculate_loglike(dict(sw_cutoff_um=0.)), -np.inf)
            with self.assertRaisesRegex(ValueError, "A_sw"):
                fit.calculate_model(dict(A_s=.2, A_sw=.4))
