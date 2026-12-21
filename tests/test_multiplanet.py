"""CPU regression tests for multiplanet transits, FastChem parameters and restart inputs."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from scipy.stats import multivariate_normal

import heliosret as hr
from heliosret.inference.execution import try_forward
from heliosret.parameters.composition import composition_columns
from heliosret.engines.atmosphere import Forward
from heliosret.chemistry.equilibrium import normalize_profiles
from heliosret.io.descriptions import make_retrieval
from heliosret.engines.warm_start import convert_run_options_to_vector


def make_dataset(depths, errors, group):
    return hr.Dataset.from_bins("transit", [3., 4.], [3.1, 4.1], depths, errors, name=group, groups=[group] * 2)


class PlanetFixture(unittest.TestCase):
    def setUp(self):
        self.b = make_dataset([10000., 9990.], [[10., 15.], [14., 21.]], "b")
        self.c = make_dataset([401., 410.], [10., 20.], "c")
        self.data = hr.MultiplanetTransit(self.b, self.c, [-62., -110.])
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        wavelengths = np.array([3., 4., 5.]) * 1.e-4
        with h5py.File(self.folder / "star.h5", "w") as h:
            h["grid/lambda"], h["grid/star"] = wavelengths, np.ones(3)
        with h5py.File(self.folder / "H2_opac_ip_kdistr.h5", "w") as h:
            h["center wavelengths"], h["wavelength width of bins"] = wavelengths, np.ones(3) * 1.e-4
        self.opts = dict(star=str(self.folder / "star.h5"), opacity_dir=str(self.folder),
                         star_name="star", T_eff=5000., a_Rs=20., Rp_Rs=.1)

    def make_atmosphere(self, **changes):
        """ builds an atmosphere on the small test grids """
        options = dict(self.opts, R_star=.75, gravity=1800., gases=["H2", "CO"], fill="H2",
                       profile="isothermal", log_p_surf=1., sampling_opacity_dir=str(self.folder))
        options.update(changes)
        return hr.Atmosphere(**options)


class MultiplanetTests(PlanetFixture):
    def test_normalized_gaussian(self):
        y = np.array([[9995., 9998., 400., 400.], [10020., 9970., 395., 395.]])
        jitter = np.array([[0., 0., 0., 0.], [5., 5., 2., 2.]])
        expected = []
        for model, noise in zip(y, jitter):
            cov = np.diag(self.data.err**2 + noise**2)
            cov[:2, 2:] = cov[2:, :2] = np.diag(self.data.covariance_ppm2)
            expected.append(multivariate_normal.logpdf(model, self.data.depth, cov))
            res = model - self.data.depth
            self.assertAlmostEqual(self.data.calculate_chi2(model, noise), res @ np.linalg.solve(cov, res))
        np.testing.assert_allclose(self.data.calculate_loglike(y, jitter), expected)
        self.assertAlmostEqual(self.data.calculate_loglike(y[0]), expected[0])

    def test_integrated_depths_against_dense_gaussian(self):
        paired = hr.MultiplanetTransit(self.b, self.c, [-62., -110.], baseline_sigma_ppm=[100., 70.])
        data = hr.Dataset.from_description(json.loads(json.dumps(paired.get_description())))
        model = np.array([[9900., 9905., 470., 470.], [9970., 9980., 425., 425.]])
        jitter = np.array([[0., 0., 0., 0.], [2., 2., 5., 5.]])
        design = np.repeat(np.eye(2), 2, axis=0)
        prior = np.diag(data.baseline_sigma_ppm**2)
        means, covs = data.conditional_offsets(model, jitter)
        ll = data.calculate_loglike(model, jitter)
        for n, pred in enumerate(model):
            cov = np.diag(data.err**2 + jitter[n]**2)
            cov[:2, 2:] = cov[2:, :2] = np.diag(data.covariance_ppm2)
            full = cov + design @ prior @ design.T
            self.assertAlmostEqual(ll[n], multivariate_normal.logpdf(pred, data.depth, full))
            gain = prior @ design.T @ np.linalg.inv(full)
            np.testing.assert_allclose(means[n], gain @ (data.depth - pred))
            np.testing.assert_allclose(covs[n], prior - gain @ design @ prior)
        companion = hr.BareRock(Rp_Rs=np.sqrt(470.e-6))
        with hr.Retrieval(hr.BareRock(**self.opts), data, companion=companion) as fit:
            fit.add_uniform_prior("Rp_Rs", .0995, .1005)
            fit.add_uniform_prior("jitter_b", 0., 5.)
            path = str(self.folder / "integrated")
            fit.run(path, n_like_max=100, n_live=50, seed=8, verbose=False)
            post = hr.load_posterior(path)
            self.assertLess(post.calculate_data_mismatch(), 1.e-10)
            low, centre, high = 470. + post.calculate_baseline_quantiles()["baseline_c_ppm"]
            self.assertTrue(380. < low < centre < high < 430.)
            draws = post.calculate_band_depths("transit", baseline="draw")
            np.testing.assert_allclose(draws[:, 2], draws[:, 3])
            for index, name in enumerate(("b", "c")):
                selected = post.calculate_band_depths("transit", baseline="draw", planet=name)
                np.testing.assert_array_equal(selected, np.split(draws, 2, axis=1)[index])

    def test_marginalize_only_one_planet(self):
        models = np.array([[9990., 9992., 400., 400.], [9991., 9988., 410., 410.]])
        jitter = np.array([[0., 0., 0., 0.], [5., 5., 2., 2.]])
        for widths in [(100., 0.), (0., 70.)]:
            data = hr.MultiplanetTransit(self.b, self.c, [-62., -110.], baseline_sigma_ppm=widths)
            mean, cov = data.conditional_offsets(models, jitter)
            fixed = widths.index(0.)
            np.testing.assert_array_equal(mean[:, fixed], 0.)
            np.testing.assert_array_equal(cov[:, fixed], 0.)
            expected = []
            for model, noise in zip(models, jitter):
                full = np.diag(data.err**2 + noise**2)
                full[:2, 2:] = full[2:, :2] = np.diag(data.covariance_ppm2)
                design = np.repeat(np.diag(widths), 2, axis=0)
                expected.append(multivariate_normal.logpdf(model, data.depth, full + design @ design.T))
            np.testing.assert_allclose(data.calculate_loglike(models, jitter), expected, rtol=1.e-12)
        companion = hr.BareRock(Rp_Rs=np.sqrt(410.e-6))
        with hr.Retrieval(hr.BareRock(**self.opts), data, companion=companion) as fit:
            fit.add_uniform_prior("Rp_Rs", .0995, .1005)
            fit.add_uniform_prior("jitter_b", 0., 5.)
            path = str(self.folder / "only_c")
            fit.run(path, n_live=50, n_like_max=100, seed=8, verbose=False)
            post = hr.load_posterior(path)
            self.assertLess(post.calculate_data_mismatch(), 1.e-10)
            self.assertEqual(list(post.calculate_baseline_quantiles()), ["baseline_c_ppm"])
            draws = post.calculate_band_depths("transit", baseline="draw")
            np.testing.assert_array_equal(draws[:, :2], post.blobs["transit"][:, :2])
            np.testing.assert_array_equal(draws[:, 2], draws[:, 3])
            self.assertGreater(np.std(draws[:, 2]), 0.)
        for widths in [(0., 0.), (-1., 1.), (0., np.inf)]:
            with self.assertRaises(ValueError):
                hr.MultiplanetTransit(self.b, self.c, [-62., -110.], baseline_sigma_ppm=widths)

    def test_gas_reference_pressure(self):
        model = hr.Atmosphere(**self.opts, gases=["H2", "He"], R_star=.75, gravity=1901.,
                              fill="H2", profile="isothermal", log_p_surf=2.)
        self.assertNotIn("log_p_ref", model.list_parameters())
        gas = model.copy(helios={"planet_type": "gas"})
        fit = hr.Retrieval(gas, self.data, companion=hr.BareRock(Rp_Rs=.02))
        fit.add_uniform_prior("log_p_ref", -6., 2.)
        fit.fix("log_x_He", -1.)
        fit.fix("T_iso", 900.)
        fit.check()
        other = make_retrieval(json.loads(json.dumps(fit.make_reference().get_description())))
        self.assertEqual(fit.priors, other.priors)
        forward = object.__new__(Forward)
        forward.settings = gas.make_helios_settings()
        forward.fixed, forward.kappa, forward.composition = dict(log_p_surf=2.), .28, "equilibrium"
        forward.equilibrium = {"elements": "asplund_2021.dat"}
        forward.R_star, forward.T_star = 5.e8, 5000.
        forward.toa_ratio, forward.toa_default, forward.layers_per_decade = .01, .1, None
        args = dict(log_Z=0., C_O=.6)
        self.assertNotIn("reference_pressure", forward.make_run_options(args))
        for log_p in (-6., -2., 1., 2.):
            options = forward.make_run_options(dict(args, log_p_ref=log_p))
            self.assertAlmostEqual(options["reference_pressure"], 10.**(log_p + 6))
            self.assertEqual(options["boa_pressure"], 1.e8)
        for log_p in (-8., 3., np.nan):
            self.assertIsNone(forward.make_run_options(dict(args, log_p_ref=log_p)))

    def test_reject_malformed_and_singular(self):
        for cov in [[0.], [np.nan, 0], [120., 0.], [-121., 0.]]:
            with self.assertRaises(ValueError):
                hr.MultiplanetTransit(self.b, self.c, cov)
        with self.assertRaises(ValueError):
            hr.Dataset.concatenate(self.b, self.data)
        self.c.bands.reverse()
        with self.assertRaises(ValueError):
            hr.MultiplanetTransit(self.b, self.c, [0., 0.])

    def test_requires_two_models(self):
        fit = hr.Retrieval(hr.BareRock(Rp_Rs=.1), self.data)
        fit.add_uniform_prior("Rp_Rs", .09, .11)
        with self.assertRaisesRegex(ValueError, "companion"):
            fit.check()
        with self.assertRaisesRegex(ValueError, "companion"):
            fit.calculate_model(fit.find_prior_medians())
        with self.assertRaisesRegex(ValueError, "unknown parameter"):
            fit.fix("depth_c_ppm", 400.)
        with self.assertRaisesRegex(ValueError, "MultiplanetTransit"):
            hr.Retrieval(hr.BareRock(), self.b, companion=hr.BareRock()).check()

    def test_two_radii_with_custom_names(self):
        # Both radii are priors. Neither planet needs thermal inputs or GPU initialization.
        fit = hr.Retrieval(hr.BareRock(), self.data, companion=hr.BareRock(), planet_names=("inner", "outer"))
        self.addCleanup(fit.close)
        self.assertEqual(fit.find_missing_parameters(), ["inner_Rp_Rs", "outer_Rp_Rs"])
        fit.add_uniform_prior("inner_Rp_Rs", .09, .11)
        fit.add_uniform_prior("outer_Rp_Rs", .01, .03)
        fit.fix("offset_c", 3.)
        fit.fix("jitter_b", 2.)
        fit.check()
        theta = fit.find_prior_medians()
        expected = self.data.calculate_loglike([1.e4, 1.e4, 403., 403.], [2., 2., 0., 0.])
        self.assertAlmostEqual(fit.calculate_loglike(theta), expected)
        with make_retrieval(json.loads(json.dumps(fit.get_description()))) as other:
            self.assertAlmostEqual(other.calculate_loglike(theta), expected)
            self.assertEqual(other.planet_names, ("inner", "outer"))
        fit.fix("outer_Rp_Rs", .03)
        result = fit.calculate_model(fit.find_prior_medians())
        np.testing.assert_allclose(result.transit, [1.e4, 1.e4, 900., 900.])
        np.testing.assert_allclose(result.primary.transit, [1.e4, 1.e4])
        np.testing.assert_allclose(result.companion.transit, [900., 900.])
        self.assertEqual(fit.get_value("outer_Rp_Rs"), .03)
        with self.assertRaises(ValueError):
            fit.fix("Rp_Rs", .03)
        with self.assertRaisesRegex(ValueError, "bare rock"):
            fit.add_dirichlet_prior(planet="outer")

    def test_invalid_names(self):
        for names in ("bc", ("one",), ("a", "b", "c"), ("b", ""), ("a", "a"), ("a", "a_b"),
                      ("offset", "outer"), ("inner", "jitter"), (5, "a")):
            with self.subTest(names=names), self.assertRaises(ValueError):
                hr.Retrieval(hr.BareRock(), self.data, companion=hr.BareRock(), planet_names=names)

    def test_legacy_coordinates(self):
        # The old prior was uniform in depth. Its integration measure stays in ppm.
        old = hr.Retrieval(hr.BareRock(Rp_Rs=.1), self.data).get_description()
        old["priors"] = {"depth_c_ppm": ["uniform", 300., 500.]}
        with make_retrieval(old) as fit:
            fit.check()
            self.assertEqual(fit.get_description(), old)
            result = fit.calculate_model(fit.find_prior_medians())
            np.testing.assert_allclose(result.transit, [1.e4, 1.e4, 400., 400.])
            self.assertAlmostEqual(fit.calculate_loglike({"depth_c_ppm": 401.}),
                                   self.data.calculate_loglike([1.e4, 1.e4, 401., 401.]))

    def test_posterior_round_trip(self):
        with hr.Retrieval(hr.BareRock(), self.data, companion=hr.BareRock(),
                          planet_names=("inner", "outer")) as fit:
            fit.add_uniform_prior("inner_Rp_Rs", .0995, .1005)
            fit.add_uniform_prior("outer_Rp_Rs", .019, .021)
            path = str(self.folder / "paired")
            fit.run(path, n_like_max=100, n_live=50, seed=4, verbose=False)
            post = hr.load_posterior(path)
            self.assertLess(post.calculate_data_mismatch(), 1.e-10)
            self.assertEqual(post.calculate_chi2()["transit"][1], 4)
            np.testing.assert_allclose(post.blobs["transit"][:, 2], post.parameters["outer_Rp_Rs"]**2 * 1.e6)
            np.testing.assert_allclose(post.blobs["transit"][:, 0], post.parameters["inner_Rp_Rs"]**2 * 1.e6)
            self.addCleanup(post.retrieval.close)
            for name in ("outer", "inner", "outer"):
                bands = post.calculate_band_depths("transit", planet=name)
                np.testing.assert_allclose(bands[:, 0], post.parameters[name + "_Rp_Rs"]**2 * 1.e6)
                draws = post.calculate_draws(4, planet=name, verbose=False)
                np.testing.assert_allclose(draws["transit_bands"], bands[draws["index"]])
                np.testing.assert_allclose(draws["transit_depth"], bands[draws["index"]])
            with self.assertRaisesRegex(ValueError, "unknown planet"):
                post.calculate_band_depths("transit", planet="b")

    def test_bare_rock_spectrum(self):
        with hr.BareRock(Rp_Rs=.02) as rock:
            model = rock.calculate_spectra(transit=self.c)
            np.testing.assert_allclose(model.transit, 400.)
            np.testing.assert_allclose(model.transit_spectrum[1], 400.)
            self.assertIsNone(model.eclipse)

    def test_equilibrium_parameters(self):
        atmosphere = hr.Atmosphere(**self.opts, gases=["H2", "He", "CO", "CS2"], R_star=.75, gravity=1901.,
                                   equilibrium={"free_gases": ["CS2"]}, profile="isothermal", log_p_surf=2.)
        fit = hr.Retrieval(atmosphere, self.data, companion=hr.BareRock())
        self.assertCountEqual(fit.find_missing_parameters(), ["log_Z", "C_O", "log_x_CS2", "T_iso", "c_Rp_Rs"])
        for name, limits in dict(log_Z=(-1, 2), C_O=(.1, 1.5), log_x_CS2=(-12, -2),
                                 T_iso=(400, 1600), c_Rp_Rs=(.01, .03)).items():
            fit.add_uniform_prior(name, *limits)
        fit.check()
        self.assertEqual(set(fit.draw_prior(3)), set(fit.priors))
        ref = make_retrieval(json.loads(json.dumps(fit.make_reference().get_description())))
        self.assertEqual(ref.model.equilibrium["free_gases"], ["CS2"])
        self.assertTrue(ref.model.equilibrium["element_budget"])
        old = json.loads(json.dumps(fit.get_description()))
        del old["model"]["arguments"]["equilibrium"]["element_budget"]
        self.assertFalse(make_retrieval(old).model.equilibrium["element_budget"])
        self.assertNotIn("element_budget", old["model"]["arguments"]["equilibrium"])
        with self.assertRaisesRegex(ValueError, "element_budget"):
            atmosphere.copy(equilibrium=dict(free_gases=["CS2"], element_budget="no"))
        with self.assertRaises(ValueError):
            atmosphere.copy(profile="rce")
        rce = atmosphere.copy(profile="rce", equilibrium={})
        self.assertIn("f_factor", rce.list_parameters())
        self.assertFalse(rce.make_reference().warm_start)

    def test_two_spectral_models(self):
        from unittest.mock import patch
        from heliosret.engines.prediction import Model

        # Different spectral slopes ensure a constant or copied second spectrum fails.
        def make_engine(model, *, fixed, transit, **options):
            class Spectrum:
                def __init__(self):
                    self.eclipse = None
                    self.fixed = fixed
                    self.warm_starts = object()

                def __call__(self, theta, keep=False):
                    values = dict(self.fixed, **theta)
                    self.received = values
                    depths = 1.e6 * values["Rp_Rs"]**2 + np.array([-1., 1.]) * values["T_iso"] / 100.
                    return Model(transit=depths, eclipse=None, runtime=.02, residual=None, converged=True,
                                 climate_status="not_run", T_surface=values["T_iso"], f=.5, T_scale=None)

            return Spectrum()

        primary = self.make_atmosphere(T_iso=600., log_x_CO=-2.)
        companion = self.make_atmosphere(Rp_Rs=.02, log_x_CO=-5.)
        with patch.object(hr.Atmosphere, "make_forward", make_engine), hr.Retrieval(
                primary, self.data, companion=companion, planet_names=("inner", "outer")) as fit:
            self.assertEqual(fit.find_missing_parameters(), ["outer_T_iso"])
            fit.add_uniform_prior("outer_T_iso", 900., 1100.)
            fit.fix("inner_T_iso", 800.)
            fit.check()
            starts = fit.forward.warm_starts
            try_forward(fit, False)
            self.assertEqual(fit.forward.warm_starts, starts)
            theta = fit.find_prior_medians()
            prediction = fit.calculate_model(theta)
            expected = np.array([9992., 10008., 390., 410.])
            np.testing.assert_allclose(prediction.transit, expected)
            np.testing.assert_allclose(prediction.companion.transit, expected[2:])
            # Attributes of one planet have no implicit meaning for the pair.
            self.assertFalse(hasattr(fit.forward, "received"))
            self.assertEqual(fit.forward.primary.received["log_x_CO"], -2.)
            self.assertEqual(fit.forward.companion.received["log_x_CO"], -5.)
            self.assertAlmostEqual(fit.calculate_loglike(theta), self.data.calculate_loglike(expected))
            # Named thermal diagnostics must survive sampling independently for each atmosphere.
            fields = np.dtype(fit.sampler.blobs_dtype)
            result = np.array([fit.sampler.calculate_loglike(theta)[1:]], dtype=fields)
            self.assertEqual(result["inner_T_surface"][0], 800.)
            self.assertEqual(result["outer_T_surface"][0], 1000.)
            self.assertEqual(result["outer_f"][0], .5)
            self.assertNotIn("T_surface", fields.names)
            changed = fit.calculate_model(dict(outer_T_iso=900.))
            np.testing.assert_allclose(changed.transit, [9992., 10008., 391., 409.])

    def test_failed_climate_cannot_borrow_residual(self):
        from unittest.mock import Mock
        from heliosret.engines.prediction import Model
        from heliosret.engines.multiplanet import MultiplanetForward
        from heliosret.inference.likelihood import accepts_climate

        # A successful model's small residual must never mask the other solver's failure.
        good = Model(runtime=1., transit=self.b.depth, climate_status="converged", residual=1.e-6, converged=True)
        failed = Model(runtime=2., transit=self.c.depth, climate_status="failed", residual=None, converged=False)
        for first, second in ((good, failed), (failed, good)):
            primary = Mock(eclipse=None, return_value=first)
            companion = Mock(eclipse=None, return_value=second)
            forward = MultiplanetForward(primary, companion, ("inner_", "outer_"), {}, self.data)
            prediction = forward({}, keep=True)
            self.assertFalse(accepts_climate(prediction, 1.e-3))
            self.assertIsNone(prediction.residual)
            self.assertEqual(prediction.runtime, 3.)
            self.assertEqual(prediction.primary.runtime, first.runtime)
            companion.return_value = None
            self.assertIsNone(forward({}))

    def test_cleanup_after_companion_startup_failure(self):
        from unittest.mock import Mock, patch
        from heliosret.engines.resources import register_forward

        # The primary may already hold GPU allocations when the companion fails.
        engine = Mock()
        register_forward(engine)
        with patch.object(hr.BareRock, "make_forward", side_effect=[engine, RuntimeError("startup")]):
            with hr.Retrieval(hr.BareRock(), self.data, companion=hr.BareRock()) as fit:
                with self.assertRaisesRegex(RuntimeError, "startup"):
                    fit.calculate_model({})
        engine.close.assert_called_once_with()

    def test_independent_composition_priors(self):
        inner = self.make_atmosphere(T_iso=800.)
        outer = self.make_atmosphere(T_iso=500.)
        fit = hr.Retrieval(inner, self.data, companion=outer, planet_names=("red", "blue"))
        fit.add_mixing_ratio_priors(1.e-6, 1.e-2, fill="H2", planet="red")
        fit.add_dirichlet_prior(planet="blue")
        fit.check()
        self.assertEqual(set(fit.priors), {"red_log_x_CO", "blue_dir_1"})
        restored = make_retrieval(json.loads(json.dumps(fit.get_description())))
        self.assertEqual(restored.get_description(), fit.get_description())
        self.assertEqual([planet.composition_type for planet in restored.list_planets()], ["vmr", "dirichlet"])
        restored.add_uniform_prior("blue_log_p_surf", -4., 2.)
        restored.add_partial_pressure_priors(1.e-6, 1., planet="blue")
        restored.check()
        self.assertEqual(set(restored.priors), {"red_log_x_CO", "blue_log_p_CO", "blue_log_p_H2"})
        with self.assertRaisesRegex(ValueError, "unknown planet"):
            fit.add_dirichlet_prior(planet="missing")
        # The two physical planets can choose different orbital parameters.
        fit.add_uniform_prior("red_a_Rs", 10., 30.)
        fit.add_uniform_prior("blue_T_eq0", 500., 900.)
        fit.check()
        fit.add_uniform_prior("blue_a_Rs", 10., 30.)
        with self.assertRaisesRegex(ValueError, "blue_a_Rs.*blue_T_eq0"):
            fit.check()

    def test_tuning_and_reference_for_either_planet(self):
        from heliosret.inference.tuning import list_candidates, make_candidate

        rock = hr.BareRock(Rp_Rs=.02)
        gas = self.make_atmosphere(T_iso=800., log_x_CO=-3.)
        climate = self.make_atmosphere(profile="rce", log_x_CO=-4.)
        for first, second in ((rock, gas), (gas, rock), (gas, climate)):
            fit = hr.Retrieval(first, self.data, companion=second, planet_names=("first", "second"))
            trial = make_candidate(fit, list_candidates(first, companion=second)[0])
            reference = trial.make_reference()
            self.assertEqual(reference.planet_names, fit.planet_names)
            for initial, candidate, target in zip(fit.list_planets(), trial.list_planets(), reference.list_planets()):
                if initial.model.gases:
                    self.assertEqual(candidate.model.layers_per_decade, 2.)
                    self.assertIsNone(target.model.layers_per_decade)
                    self.assertFalse(target.model.warm_start)
                    if initial.model.profile["type"] == "isothermal":
                        self.assertEqual(candidate.model.criterion, initial.model.criterion)
                    else:
                        self.assertEqual(candidate.model.criterion, .01)
                else:
                    self.assertIs(candidate.model, rock)
                    self.assertIs(target.model, rock)

    def test_geometric_transit_and_primary_eclipse(self):
        # The companion transit cannot change the primary's full-phase emission.
        primary = hr.BareRock(**self.opts)
        eclipse = hr.Dataset.from_bins("eclipse", [3.], [4.], [30.], [5.])
        with hr.Retrieval(primary, [eclipse, self.data], companion=hr.BareRock(Rp_Rs=.02)) as fit:
            fit.add_uniform_prior("c_Rp_Rs", .01, .03)
            fit.check()
            first = fit.calculate_model(dict(c_Rp_Rs=.015))
            second = fit.calculate_model(dict(c_Rp_Rs=.025))
            np.testing.assert_array_equal(first.eclipse, second.eclipse)
            np.testing.assert_allclose(first.transit[2:], 225.)
            np.testing.assert_allclose(second.transit[2:], 625.)
            expected = eclipse.calculate_loglike(first.eclipse) + self.data.calculate_loglike(first.transit)
            self.assertAlmostEqual(fit.calculate_loglike(dict(c_Rp_Rs=.015)), expected)
        with self.assertRaisesRegex(ValueError, "transit-only"):
            hr.BareRock(Rp_Rs=.02).make_forward(eclipse=eclipse)

    def test_composition(self):
        x, _, valid, _ = composition_columns(["H2", "He", "CO"], "vmr", dict(log_p_surf=2., log_x_CO=-1.),
                                             {"H2": .85, "He": .15})
        self.assertTrue(valid)
        self.assertAlmostEqual(x["H2"], .765)
        self.assertAlmostEqual(x["He"], .135)
        with self.assertRaises(ValueError):
            composition_columns(["H2", "He"], "vmr", dict(log_p_surf=2.), {"H2": .85, "He": .3})
        y = normalize_profiles(dict(H2=np.array([.8, .6]), CO=np.array([.1, .3]), CS2=np.array([.1, .1])),
                               dict(CS2=1.e-4))
        np.testing.assert_allclose(sum(y.values()), 1.)
        np.testing.assert_allclose(y["CS2"], 1.e-4)
        np.testing.assert_allclose(y["H2"] / y["CO"], [8., 2.])

    def test_warm_inputs(self):
        f = object.__new__(Forward)
        f.fixed, f.equilibrium = {"log_p_surf": 2.}, {"elements": "asplund_2021.dat"}
        f.composition, f.kappa, f.R_star, f.T_star = "equilibrium", "chemistry", 5.e8, 5200.
        f.settings = dict(orbital_distance=.08, surface_gravity=1901.)
        f.toa_ratio, f.toa_default, f.layers_per_decade = .01, 1., None
        vectors = []
        for z, ratio, heat in [(0., .5, .3), (1., .5, .3), (1., .6, .3), (1., .6, .4)]:
            opts = f.make_run_options(dict(log_Z=z, C_O=ratio, f_factor=heat))
            self.assertEqual(opts["chemistry"]["metallicity"], 10.**z)
            self.assertEqual(opts["use_f_approximation_formula"], "no")
            self.assertEqual(opts["f_factor"], heat)
            vectors.append(tuple(convert_run_options_to_vector(opts, ["H2", "He"])))
        self.assertEqual(len(set(vectors)), len(vectors))


if __name__ == "__main__":
    unittest.main()
