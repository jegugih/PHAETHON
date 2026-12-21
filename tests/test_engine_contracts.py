""" checks engine isolation, numerical failures, sampling and legacy import paths """
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import h5py
import numpy as np

import heliosret as hr
from heliosret.engines.atmosphere import Forward
from heliosret.engines.errors import ModelFailure
from heliosret.engines.radiation import get_stellar_grid, read_star_flux
from heliosret.engines.resources import TransmissionBackend, make_backend_key
from tests.test_multiplanet import PlanetFixture


class ResourceTests(PlanetFixture):
    def test_read_only_stellar_spectra(self):
        star = self.opts["star"]
        original = get_stellar_grid(star, "grid/star")
        self.assertIs(original, get_stellar_grid(star, "grid/star"))
        with self.assertRaises(ValueError):
            original[0] = 10.

        # Public reads return independently writable copies.
        separate = read_star_flux(star, "grid/star")
        separate[0] = 3.
        self.assertEqual(original[0], 1.)
        with h5py.File(star, "r+") as handle:
            handle["grid/star"][0] = 2.
        self.assertEqual(get_stellar_grid(star, "grid/star")[0], 2.)

    def test_backend_lifetime_and_grid_identity(self):
        model = self.make_atmosphere()
        settings = model.make_helios_settings()
        star = model.star, model.star_dataset
        post = dict(opacity_dir=model.opacity_dir, star_dataset=star[1])

        def make_key(gases=model.gases, **changes):
            return make_backend_key(model.param_file, gases, model.opacity_dir, star, post, dict(settings, **changes))

        engine = Mock()
        backend = TransmissionBackend(engine, make_key())
        self.assertTrue(backend.matches(make_key(surface_gravity=2000., orbital_distance=.1, radius_planet=.25)))
        self.assertFalse(backend.matches(make_key(gases=["H2"])))
        self.assertFalse(backend.matches(make_key(planet_type="gas")))
        self.assertFalse(backend.matches(make_key(temperature_star=6000.)))
        self.assertFalse(backend.matches(None))

        # Both models can close in either order and the last one owns the final release.
        self.assertIs(backend.acquire(), backend.acquire())
        backend.release()
        engine.close.assert_not_called()
        backend.release()
        engine.close.assert_called_once_with()
        self.assertFalse(backend.matches(make_key()))

    def test_configuration_errors_leave_the_transmission_pass(self):
        engine = Forward.__new__(Forward)
        engine.gpu, engine.helios, engine.ht = nullcontext(), Mock(), Mock()
        engine.trans_range = (3., 5.)
        engine.transit, engine.composition = self.b, "vmr"
        engine.profile, engine.R_star, engine.fixed = {"type": "isothermal"}, 1.e9, {"Rp_Rs": .1}
        with patch.dict("sys.modules", helios_transmission=engine.ht):
            engine._set_up_transmission({})
        result = SimpleNamespace(p_surface=1., p_int=np.array([1., .01]))
        engine.ht.calculate_transit_spectrum.side_effect = ValueError("invalid grid")
        with self.assertRaisesRegex(ValueError, "invalid grid"):
            engine.calculate_transit_spectrum({}, result, scale=1.)
        engine.ht.calculate_transit_spectrum.side_effect = FloatingPointError("integration")
        with self.assertRaises(ModelFailure):
            engine.calculate_transit_spectrum({}, result, scale=1.)

    def test_prescribed_temperature_rejection(self):
        engine = Forward.__new__(Forward)
        engine.helios = Mock()
        engine.make_temperature_function = lambda *args: lambda pressure: np.array([-1.])
        engine.helios.prescribe.side_effect = lambda calculate_temperature, **options: calculate_temperature(1.)
        self.assertIsNone(engine.make_prescribed_atmosphere({}, {}))
        engine.helios.prescribe.side_effect = ValueError("unknown species")
        with self.assertRaisesRegex(ValueError, "unknown species"):
            engine.make_prescribed_atmosphere({}, {})


class BatchTests(PlanetFixture):
    def check_columns(self, theta, fit):
        """ compares every returned field except elapsed time against pointwise evaluations """
        sampler = fit.sampler
        batched = sampler.calculate_loglike_batch(theta)
        scalar = [sampler.calculate_loglike(dict(zip(theta, row))) for row in zip(*theta.values())]
        names = ["loglike"] + [field[0] for field in sampler.blobs_dtype]
        for name, actual, expected in zip(names, batched, zip(*scalar), strict=True):
            if name != "runtime":
                np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-10, err_msg=name)

    def test_geometric_transit_and_rejections(self):
        with hr.Retrieval(hr.BareRock(), self.b) as fit:
            fit.add_uniform_prior("Rp_Rs", .01, .15)
            theta = dict(Rp_Rs=np.linspace(.02, .12, 70), jitter_transit=np.linspace(1., 4., 70))
            self.check_columns(theta, fit)
            theta["Rp_Rs"][-1] = -1.
            self.check_columns(theta, fit)

    def test_eclipse_and_transit_with_asymmetric_noise(self):
        eclipse = hr.Dataset.from_bins("eclipse", [3., 4.], [4., 5.], [5., 10.], [[2., 3.], [3., 5.]])
        theta = dict(Rp_Rs=np.linspace(.08, .1, 6), T_eff=np.linspace(4750., 5200., 6),
                     A_s=np.linspace(.1, .5, 6), a_Rs=np.linspace(18., 22., 6),
                     offset_b=np.arange(6.), jitter_eclipse=np.linspace(0., 10., 6))
        for dayside, cutoff in (("uniform", None), ("rings", 4.5)):
            model = hr.BareRock(**self.opts, dayside=dayside, albedo_cutoff_um=cutoff, band_table=(10., 2000., 5.))
            with hr.Retrieval(model, [self.b, eclipse]) as fit:
                if dayside == "rings":
                    theta["f_beam"] = np.linspace(0., 1., 6)
                self.assertIsNotNone(fit.forward.calculate_batch(theta))
                self.check_columns(theta, fit)

                # A point outside the table must use direct disk integration.
                varied = dict(theta, a_Rs=np.array([2., 18., 19., 20., 21., 22.]))
                self.assertIsNone(fit.forward.calculate_batch(varied))
                self.check_columns(varied, fit)

    def test_batched_sampler_reload(self):
        prefix = str(self.folder / "fit")
        with hr.Retrieval(hr.BareRock(), self.b) as fit:
            fit.add_uniform_prior("Rp_Rs", .099, .101)
            fit.add_uniform_prior("jitter_transit", 1., 5.)
            fit.run(prefix, n_live=30, n_eff=30, n_like_max=96, n_batch=16, seed=7, verbose=False)
        post = hr.load_posterior(prefix)
        self.assertLess(post.calculate_data_mismatch(), 1.e-10)
        self.assertEqual(post.blobs["transit"].shape, (len(post.theta), len(self.b)))


class ImportTests(PlanetFixture):
    def test_public_and_historical_paths(self):
        from heliosret import equilibrium, forward, heat_capacity, models, planets, posterior, retrieval, reweighting, tuning
        from heliosret.chemistry import equilibrium as chemistry, heat_capacity as capacity
        from heliosret.diagnostics.predictions import extract_draw
        from heliosret.inference import reweighting as weights, tuning as settings

        self.assertIs(forward.Forward, Forward)
        self.assertIs(models.Atmosphere, hr.Atmosphere)
        self.assertIs(models.BareRock, hr.BareRock)
        self.assertIs(equilibrium.prescribed_profiles, chemistry.prescribed_profiles)
        self.assertIs(heat_capacity.write_kappa_file, capacity.write_kappa_file)
        self.assertIs(posterior.extract_draw, extract_draw)
        self.assertIs(reweighting.load_reweighting, weights.load_reweighting)
        self.assertIs(tuning.tune_settings, settings.tune_settings)
        self.assertIs(tuning.run_reweighting, posterior.run_reweighting)
        self.assertIs(retrieval.PlanetParameters, planets.PlanetParameters)
        self.assertIs(retrieval.split_parameters, planets.split_parameters)
        self.assertIn("H2", heat_capacity.list_gases())
        self.assertTrue(self.make_atmosphere().param_file.endswith("param_retrieval.dat"))
