""" checks the shared parameter, observation and planet paths without a GPU """
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import heliosret as hr
from tests.test_multiplanet import PlanetFixture
from heliosret.inference.sampler import PosteriorSampler
from heliosret.io.descriptions import make_retrieval


def make_transit(groups=("NRS1",), error=2.):
    """ builds one transit band per group with depths and errors in ppm """
    count = len(groups)
    return hr.Dataset.from_bins("transit", [3.] * count, [4.] * count, [390.] * count,
                                [error] * count, groups=groups)


def make_posterior(fit):
    """ stores a single model point for comparing live and replayed likelihoods """
    theta = fit.find_prior_medians()
    model = fit.calculate_model(theta)
    return hr.Posterior(list(theta), [list(theta.values())], [0.], [fit.calculate_loglike(theta)], 0.,
                        blobs={"transit": [model.transit]}, retrieval=fit)


class ObservationTests(unittest.TestCase):
    def test_reject_invalid_measurements(self):
        for error in (0., -1., np.nan, np.inf):
            with self.subTest(error=error), self.assertRaises(ValueError):
                make_transit(error=error)
        with self.assertRaises(ValueError):
            hr.Dataset.from_bins("eclipse", [1.], [2.], [np.nan], [1.])
        with self.assertRaises(ValueError):
            hr.Dataset.from_bins("transit", [1., 2.], [2.], [3.], [1.])
        with self.assertRaises(ValueError):
            hr.Dataset.from_bins("transit", [1.], [2.], [3.], [[2.], [0.]])

    def test_group_named_after_kind(self):
        data = make_transit(("transit", "other"))
        with hr.Retrieval(hr.BareRock(Rp_Rs=.02), data) as fit:
            fit.add_uniform_prior("jitter_transit", 9., 11.)
            fit.fix("jitter_other", 2.)
            self.assertEqual(fit.list_parameters().count("jitter_transit"), 1)
            expected = [10., np.sqrt(104.)]
            np.testing.assert_allclose(data.get_jitter(dict(jitter_transit=10., jitter_other=2.)), expected)
            post = make_posterior(fit)
            np.testing.assert_allclose(post.calculate_jitter("transit"), [expected])
            self.assertLess(post.calculate_data_mismatch(), 1.e-10)

    def test_reported_chi2_uses_likelihood_uncertainty(self):
        first = make_transit()
        pair = hr.MultiplanetTransit(first, make_transit(("NRS2",)), [0.])
        for data, other in ((first, None), (pair, hr.BareRock(Rp_Rs=.02))):
            with hr.Retrieval(hr.BareRock(Rp_Rs=.02), data, companion=other) as fit:
                fit.add_uniform_prior("jitter_transit", 9., 11.)
                post = make_posterior(fit)
                chi2, count = post.calculate_chi2()["transit"]
                self.assertAlmostEqual(chi2 / count, 100. / 104.)
                self.assertAlmostEqual(post.calculate_data_mismatch(), 0.)

    def test_asymmetric_errors_and_sampled_offsets(self):
        data = hr.Dataset.from_bins("eclipse", [2.], [3.], [50.], [2., 4.], groups=["red"])
        fit = hr.Retrieval(hr.BareRock(), data)
        fit.fix("jitter_eclipse", 3.)
        theta = np.array([[-5., 0.], [10., 4.]])
        raw = np.full((2, 1), 50.)
        expected = np.array([25. / 13., 100. / 41.])
        post = hr.Posterior(["offset_red", "jitter_red"], theta, [0., 0.], [-1., -2.], 0.,
                            blobs={"eclipse": raw}, retrieval=fit)
        depths = post.calculate_band_depths("eclipse")
        np.testing.assert_allclose(data.calculate_chi2(depths, post.calculate_jitter("eclipse")), expected)
        for index, row in enumerate(theta):
            values = dict(fit.values, **dict(zip(post.names, row)))
            ll = data.calculate_loglike(raw[index] + data.get_offsets(values), data.get_jitter(values))
            self.assertAlmostEqual(ll, post.calculate_stored_loglike()[index])


class ParameterTests(PlanetFixture):
    def test_fixed_alternative_cannot_mask_prior(self):
        gas = self.make_atmosphere(T_iso=800., log_x_CO=-3.)
        for fixed, sampled in (("T_eq0", "a_Rs"), ("a_Rs", "T_eq0"), ("log_chi", "log_k_f"),
                               ("log_k_f", "log_chi")):
            for reverse in (False, True):
                fit = hr.Retrieval(gas, self.b)
                if reverse:
                    fit.add_uniform_prior(sampled, 1., 2.)
                fit.fix(fixed, 1.)
                if not reverse:
                    fit.add_uniform_prior(sampled, 1., 2.)
                with self.assertRaisesRegex(ValueError, "both"):
                    fit.check()
                with self.assertRaisesRegex(ValueError, "both"):
                    fit.calculate_loglike({sampled: 1.5})
        fit = hr.Retrieval(gas, self.data, companion=gas, planet_names=("first", "last"))
        fit.add_uniform_prior("last_log_k_f", -1., 1.)
        fit.check()
        self.assertNotIn("log_chi", fit.find_planet("last").fixed)
        fit.fix("last_log_chi", -1.)
        with self.assertRaisesRegex(ValueError, "last_log_chi.*last_log_k_f"):
            fit.check()

    def test_invalid_model_albedo_and_named_companion(self):
        gas = self.make_atmosphere(T_iso=800., log_x_CO=-3.)
        rock = hr.BareRock(**self.opts, A_sw=.3)
        with patch.object(gas, "make_forward", return_value=Mock(return_value=None)):
            with hr.Retrieval(models={"hot": gas, "cold": rock}, data=self.data) as fit:
                self.assertIsNone(fit.calculate_bond_albedo({}))
                self.assertAlmostEqual(fit.calculate_bond_albedo({"cold_A_s": .4}, planet="cold"), .4)

    def test_model_mapping_and_serialization(self):
        data = hr.MultiplanetTransit(make_transit(), make_transit(), [-.1])
        models = {"alpha": hr.BareRock(Rp_Rs=.02), "beta": hr.BareRock(Rp_Rs=.03)}
        with hr.Retrieval(models=models, data=data) as fit:
            fit.add_uniform_prior("alpha_Rp_Rs", .01, .03)
            fit.check()
            with make_retrieval(json.loads(json.dumps(fit.get_description()))) as loaded:
                self.assertEqual(list(loaded.models), list(models))
                result = loaded.calculate_model(fit.find_prior_medians())
                self.assertIs(result.planets["alpha"], result.primary)
                self.assertIs(result.planets["beta"], result.companion)
                np.testing.assert_allclose(result.transit, [400., 900.])
                self.assertAlmostEqual(fit.calculate_loglike(fit.find_prior_medians()),
                                       loaded.calculate_loglike(fit.find_prior_medians()))
        with self.assertRaises(ValueError):
            hr.Retrieval(hr.BareRock(), data, models=models)

    def test_named_eclipse_and_separate_prediction(self):
        eclipse = hr.Dataset.from_bins("eclipse", [3.], [4.], [35.], [4.])
        models = {"cold": hr.BareRock(Rp_Rs=.02), "hot": hr.BareRock(**self.opts)}
        with hr.Retrieval(models=models, data=[self.data, eclipse], eclipse_planet="hot") as fit:
            fit.add_uniform_prior("hot_A_s", .1, .3)
            fit.check()
            theta = fit.find_prior_medians()
            with patch.object(models["cold"], "make_forward", side_effect=AssertionError("unused planet")):
                selected = fit.calculate_model(theta, planet="hot")
            combined = fit.calculate_model(theta)
            np.testing.assert_allclose(selected.eclipse, combined.eclipse)
            self.assertIsNone(combined.primary.eclipse)
            self.assertEqual(set(fit.calculate_loglike_terms(theta)), {"transit", "eclipse"})
            self.assertAlmostEqual(sum(fit.calculate_loglike_terms(theta).values()), fit.calculate_loglike(theta))
            with make_retrieval(fit.get_description()) as restored:
                self.assertAlmostEqual(restored.calculate_loglike(theta), fit.calculate_loglike(theta))
            with self.assertRaisesRegex(ValueError, "unknown planet"):
                fit.calculate_model(theta, planet="missing")

    def test_restore_saved_depth_coordinate(self):
        data = hr.MultiplanetTransit(make_transit(), make_transit(), [-.1])
        saved = dict(model=hr.BareRock(Rp_Rs=.02).get_description(), data=[data.get_description()],
                     priors={"depth_c_ppm": ["uniform", 300., 500.]}, values={},
                     composition=None, nonconverged="reject")
        with make_retrieval(saved) as fit:
            fit.check()
            np.testing.assert_allclose(fit.calculate_model(fit.find_prior_medians()).transit, 400.)
            self.assertEqual(fit.get_description(), saved)
            self.assertAlmostEqual(fit.calculate_loglike({"depth_c_ppm": 398.}),
                                   data.calculate_loglike([400., 398.]))


class FailureTests(unittest.TestCase):
    def test_model_errors_are_visible(self):
        sampler = PosteriorSampler({}, Mock(eclipse=None, transit=None))
        for error in (TypeError, KeyError, AttributeError, ValueError, FileNotFoundError):
            sampler.forward.side_effect = error("bad input")
            with self.assertRaises(error):
                sampler.calculate_loglike({})
        sampler.forward.side_effect = FloatingPointError("unstable")
        self.assertEqual(sampler.calculate_loglike({})[0], -np.inf)
        self.assertEqual(len(sampler.failures), 1)
