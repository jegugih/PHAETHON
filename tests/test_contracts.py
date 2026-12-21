"""CPU contracts for public imports and forward model inputs."""
import unittest
from unittest.mock import patch

import heliosret as hr
from heliosret.engines.atmosphere import Forward


class EngineTests(unittest.TestCase):
    def test_package_interface(self):
        expected = {"Atmosphere", "BareRock", "Band", "Dataset", "MultiplanetTransit",
                    "Retrieval", "Posterior", "load_posterior", "run_reweighting"}
        self.assertEqual(set(hr.__all__), expected)
        for name in expected:
            self.assertTrue(callable(getattr(hr, name)), name)

    def test_clr_floor_with_and_without_a_derived_component(self):
        engine = object.__new__(Forward)
        engine.gases, engine.fixed, engine.clr_x_min = ["N2", "CO2", "H2O"], {}, 1.e-12
        self.assertIsNone(engine.calculate_clr_mixing_ratios(dict(clr_N2=20., clr_CO2=20.)))
        result = engine.calculate_clr_mixing_ratios(dict(clr_N2=20., clr_CO2=20., clr_H2O=-20.))
        self.assertAlmostEqual(sum(result.values()), 1.)
        self.assertLess(result["H2O"], 1.e-12)


class CompositionTests(unittest.TestCase):
    def test_single_and_batch_agree(self):
        import numpy as np
        from heliosret.parameters.composition import composition_columns

        gases = ["N2", "CO2", "H2O"]
        for mode, values in [
            ("dirichlet", dict(log_p_surf=1., dir_1=np.array([0., .7]), dir_2=.25)),
            ("partial_pressures", dict(log_p_N2=np.array([-2., -1.]), log_p_CO2=0.)),
            ("vmr", dict(log_p_surf=0., log_x_CO2=np.array([-1., 0.]))),
            ("clr", dict(log_p_surf=-1., clr_N2=np.array([-2., 20.]), clr_CO2=20.)),
        ]:
            with self.subTest(mode=mode):
                columns, p, accepted, _ = composition_columns(gases, mode, values, "N2")
                for i in range(2):
                    point = {k: float(np.broadcast_to(v, (2,))[i]) for k, v in values.items()}
                    x, pressure, valid, _ = composition_columns(gases, mode, point, "N2")
                    self.assertEqual(valid, np.broadcast_to(accepted, (2,))[i])
                    self.assertAlmostEqual(pressure, np.broadcast_to(p, (2,))[i])
                    for g, v in x.items():
                        self.assertAlmostEqual(v, np.broadcast_to(columns[g], (2,))[i])

    def test_single_gas_and_invalid_fill(self):
        from heliosret.parameters.composition import composition_columns
        x, total, valid, _ = composition_columns(["N2"], "dirichlet", {"log_p_surf": 2})
        self.assertEqual((x, total, valid), ({"N2": 1.}, 100., True))
        self.assertFalse(composition_columns(["N2", "CO2"], "vmr", {"log_p_surf": 0, "log_x_CO2": 0}, "N2")[2])


class InferenceTests(unittest.TestCase):
    def test_likelihood_and_convergence_policy(self):
        from unittest.mock import Mock
        from types import SimpleNamespace
        from heliosret.inference.sampler import PosteriorSampler
        from heliosret.inference.likelihood import accepts_climate
        import numpy as np

        model = SimpleNamespace(converged=False, residual=.004, T_surface=350., T_scale=None,
                                runtime=.01, f=.4, transit=None, eclipse=np.array([50.]))
        self.assertFalse(accepts_climate(model, "reject"))
        self.assertTrue(accepts_climate(model, .005))
        model.residual = np.nan
        self.assertFalse(accepts_climate(model, .005))
        engine = Mock(return_value=model, fixed={}, eclipse=None, transit=None)
        sampler = PosteriorSampler({}, engine, nonconverged="accept")
        model.eclipse = None
        self.assertEqual(sampler.calculate_loglike({})[0], 0.)
        from heliosret import Dataset
        engine.eclipse = Dataset.from_bins("eclipse", [1.], [2.], [50.], [2.])
        model.eclipse = np.array([np.nan])
        self.assertEqual(sampler.calculate_loglike({})[0], -np.inf)

    def test_invalid_prior_parameters(self):
        from heliosret.inference.priors import make_distribution
        for prior in [(), ("normal", 0, 0), ("truncnorm", 0, -1, 0, 2),
                      ("beta", 0, 2), ("uniform", 2, 1), ("normal", 1)]:
            with self.subTest(prior=prior), self.assertRaises(ValueError):
                make_distribution(prior)

    def test_archive_and_weighted_cache_key(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from heliosret import load_posterior
        from heliosret.inference.sampler import PosteriorSampler
        import numpy as np

        run = Mock(log_z=-4., n_like=10, n_eff=2, wall_time=.1)
        run.posterior.return_value = ({"A_sw": np.array([.1, .2])}, np.log([.3, .7]), np.array([-3., -2.]),
                                      np.array([(300.,), (310.,)], dtype=[("T_surface", float)]))
        with TemporaryDirectory() as directory:
            path = directory + "/run_posterior.npz"
            PosteriorSampler({"A_sw": ("uniform", 0, 1)}, log_prior_acceptance=-1.).save(run, path)
            posterior = load_posterior(path)
            self.assertEqual(posterior.log_z, -3.)
            self.assertEqual(posterior.blobs["T_surface"][0], 300.)
            key = posterior.make_key()
            posterior.log_w = posterior.log_w[::-1]
            self.assertNotEqual(key, posterior.make_key())


class ResourceTests(unittest.TestCase):
    def test_bounded_spectra_engines_and_context_cleanup(self):
        from unittest.mock import Mock
        from heliosret.models.planet import Planet
        from heliosret.engines.resources import register_forward

        planet = Planet()
        planet._spectra_forwards = {}
        planet.list_parameters = lambda: []
        planet.find_missing_parameters = lambda given: []
        planet.make_fixed = lambda sampled: {}
        engines = []

        def build(eclipse, transit):
            engine = Mock()
            engines.append(engine)
            register_forward(engine)
            return engine

        planet.make_forward = build
        with self.assertRaisesRegex(RuntimeError, "stop"), planet:
            for band in [(1, 2), (2, 3), (1, 2), (3, 4)]:
                planet.calculate_spectra(eclipse=band)
            self.assertEqual(len(engines), 3)
            engines[1].close.assert_called_once()
            engines[0].close.assert_not_called()
            raise RuntimeError("stop")
        planet.close()
        for engine in engines:
            engine.close.assert_called_once()

    def test_validation_precedes_cuda(self):
        with patch("heliosret.engines.atmosphere.make_own_context") as allocate:
            with self.assertRaisesRegex(ValueError, "emission"):
                Forward("missing", [], "", None, {}, emission="unknown")
            allocate.assert_not_called()


class ProjectionTests(unittest.TestCase):
    def test_bands_track_changes_in_star_centers_and_widths(self):
        from heliosret import Dataset
        import numpy as np

        starts = np.arange(1., 1.9, .04)
        dataset = Dataset.from_bins("transit", starts, starts + .03, starts * 0., starts * 0. + 1.)
        lam = np.arange(.95, 2., .001)
        dlam, flux, depth = np.gradient(lam), lam ** 2, np.sin(lam)
        for update in (None, flux, lam, dlam):
            if update is not None:
                update[75:120] *= 1.0001
            weights = Dataset.from_description(dataset.get_description()).calculate_weight_matrix(lam, dlam)
            old = weights * flux[None, :]
            expected = 1e6 * (old @ depth) / old.sum(axis=1)
            np.testing.assert_allclose(dataset.calculate_transit_depths(lam, dlam, depth, flux), expected, rtol=1e-13)
            np.testing.assert_allclose(dataset.calculate_eclipse_depths(lam, dlam, depth, flux, .01),
                                       100 * (weights @ depth) / (weights @ flux), rtol=1e-13)
        with self.assertRaises(ValueError):
            dataset.calculate_transit_depths(lam, dlam, depth, np.zeros_like(lam))


class BandTableTests(unittest.TestCase):
    def test_range_validation(self):
        from heliosret.engines.band_table import temperature_range
        for limits in [(0., 10., 1.), (5., 1., .1), (1., 2., 0.), (1., 2., float("inf"))]:
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                temperature_range(*limits)

    def test_grey_and_step_albedo_with_a_band_crossing_the_cutoff(self):
        import h5py
        import numpy as np
        from tempfile import TemporaryDirectory
        from heliosret import Dataset, BareRock
        from heliosret.io.descriptions import make_model

        with TemporaryDirectory() as directory:
            path = directory + "/star.h5"
            lam = np.geomspace(.1, 40., 512)
            with h5py.File(path, "w") as f:
                f["grid/lambda"] = lam * 1e-4
                f["grid/star"] = 1.e10 / lam
            with h5py.File(directory + "/N2_opac_ip_kdistr.h5", "w") as f:
                f["center wavelengths"] = lam * 1e-4
                f["wavelength width of bins"] = np.gradient(lam) * 1e-4
            data = Dataset.from_bins("eclipse", [2., 4., 9.], [3., 6., 12.], [0.] * 3, [1.] * 3)
            for cutoff in (None, 5.):
                planet = BareRock(path, 3300., .04, a_Rs=20., opacity_dir=directory, sw_cutoff_um=cutoff)
                self.assertNotIn("band_table", planet.get_description()["arguments"])
                direct = planet.make_forward(data)
                tabulated = make_model(planet.copy(band_table=(10, 1100, .1)).get_description())
                self.assertIsNone(planet.make_reference())
                self.assertEqual(tabulated.make_reference().get_description(), planet.get_description())
                fast = tabulated.make_forward(data)
                for theta in (dict(A_sw=.2), dict(A_sw=.8, T_eff=3400., f_beam=.25)):
                    expected = direct(theta)
                    np.testing.assert_allclose(fast(theta).eclipse, expected.eclipse, rtol=2e-6)
                    np.testing.assert_allclose(fast(theta, keep=True).eclipse, expected.eclipse, rtol=1e-13)
                    self.assertAlmostEqual(fast(theta).T_surface, expected.T_surface, places=4)
                fast.prepare_band_table(900., 1000., 10.)
                np.testing.assert_array_equal(fast(theta).eclipse, expected.eclipse)


class ValidationTests(unittest.TestCase):
    def test_cached_validation_needs_no_engine(self):
        import numpy as np
        from types import SimpleNamespace
        from heliosret import Posterior
        from heliosret.inference.reweighting import draw_posterior_indices, make_reweighting_key

        class Reference:
            @property
            def sampler(self):
                raise AssertionError("engine built on cache hit")

            def get_description(self):
                return {"model": "test"}

        reference = Reference()
        post = Posterior(["x"], [[1.], [2.]], np.log([.4, .6]), [-4., -3.], -3.5, path="test", retrieval=object())
        indices = draw_posterior_indices(post.log_w, 4, 1)
        key = make_reweighting_key(reference, post.theta[indices], post.log_l[indices])
        saved = SimpleNamespace(key=key, indices=indices, names=post.names, log_z=post.log_z)
        with patch("heliosret.diagnostics.validation.os.path.exists", return_value=True), \
             patch("heliosret.diagnostics.validation.load_reweighting", return_value=saved) as read:
            self.assertIs(post.validate(4, seed=1, reference=reference, verbose=False), saved)
            read.assert_called_once()
