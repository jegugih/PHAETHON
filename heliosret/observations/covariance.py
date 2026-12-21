""" evaluates paired transits with within-channel covariance [ppm²] """
import numpy as np

from .dataset import Dataset


class MultiplanetTransit(Dataset):
    """Two transit spectra in matching bands with independent 2x2 covariance blocks.

    Vectors are ordered [all primary bands, all companion bands]. The marginal
    Gaussian widths are the means of the two quoted errors. Independent jitter
    changes the diagonal only. Use distinct group names for planet-specific offsets.
    Optional baseline_sigma_ppm=(sigma_b, sigma_c) integrates independent Gaussian
    offsets common to all channels of each planet around the supplied model.
    Set one width to zero to keep that planet's model depth unchanged.
    """

    def __init__(self, primary, companion, covariance_ppm2, baseline_sigma_ppm=None):
        for data in (primary, companion):
            if data.kind != "transit" or isinstance(data, MultiplanetTransit) or not len(data):
                raise ValueError("expected two nonempty transit datasets")
            if any(v.shape != (len(data),) or not np.all(np.isfinite(v))
                   for v in (data.depth, data.err_lo, data.err_hi)) or np.any(
                       (data.err_lo <= 0) | (data.err_hi <= 0)):
                raise ValueError("expected finite transit depths and positive finite errors")

        def response(data):
            return [(band.lo, band.hi, band.get_description()["curve"]) for band in data.bands]

        if response(primary) != response(companion):
            raise ValueError("paired transits must have identical bands in the same order")
        cov = np.asarray(covariance_ppm2, float)
        if (cov.shape != (len(primary),) or not np.all(np.isfinite(cov))
                or np.any(np.abs(cov) >= primary.err * companion.err)):
            raise ValueError("expected one positive definite covariance block per channel")
        self.baseline_sigma_ppm = None
        if baseline_sigma_ppm is not None:
            widths = np.asarray(baseline_sigma_ppm, float)
            if widths.shape != (2,) or not np.all(np.isfinite(widths) & (widths >= 0)) or not widths.any():
                raise ValueError("expected two finite nonnegative widths with at least one positive")
            self.baseline_sigma_ppm = widths
        self.primary, self.companion = primary, companion
        self.datasets = (primary, companion)
        self.covariance_ppm2 = cov.copy()
        super().__init__("transit", primary.bands + companion.bands, np.r_[primary.depth, companion.depth],
                         np.r_[primary.err, companion.err], name=f"{primary.name} + {companion.name}",
                         groups=np.r_[primary.groups, companion.groups])

    def get_description(self):
        return dict(kind="transit", primary=self.primary.get_description(),
                    companion=self.companion.get_description(), covariance_ppm2=self.covariance_ppm2.tolist(),
                    **({} if self.baseline_sigma_ppm is None else
                       {"baseline_sigma_ppm": self.baseline_sigma_ppm.tolist()}))

    def _blocks(self, model_ppm, jitter_ppm):
        model = np.asarray(model_ppm, float)
        if model.shape[-1:] != (len(self),):
            raise ValueError("expected the two concatenated transit predictions")
        variance = self.err ** 2
        if jitter_ppm is not None:
            variance = variance + np.square(jitter_ppm)
        a, b = np.split(variance, 2, axis=-1)
        u, v = np.split(self.depth - model, 2, axis=-1)
        return a, b, u, v

    def conditional_offsets(self, model_ppm, jitter_ppm=None):
        """Mean and covariance of the two common depth offsets given the paired data and atmosphere.

        baseline_sigma_ppm gives independent Gaussian prior widths around zero in ppm.
        The data induce posterior correlation. A model batch has one mean per row and
        shares the covariance unless jitter differs between rows.
        """
        if self.baseline_sigma_ppm is None:
            raise ValueError("conditional offsets require baseline_sigma_ppm")
        a, b, u, v = self._blocks(model_ppm, jitter_ppm)
        c = self.covariance_ppm2
        det = a * b - c**2
        aa, bb, ab = b / det, a / det, -c / det
        # In units of the prior widths, the precision is I + S X^T W X S.
        # A zero width then drops out exactly, without an infinite precision.
        i, j = self.baseline_sigma_ppm
        A, B, C = 1 + aa.sum(axis=-1)*i**2, 1 + bb.sum(axis=-1)*j**2, ab.sum(axis=-1)*i*j
        normalizer = A * B - C**2
        covariance = np.stack([B*i*i, -C*i*j, -C*i*j, A*j*j], axis=-1).reshape(A.shape + (2, 2))
        covariance /= normalizer[..., None, None]
        rhs = np.stack([(aa*u + ab*v).sum(axis=-1), (ab*u + bb*v).sum(axis=-1)], axis=-1)
        mean = np.einsum("...ij,...j->...i", covariance, rhs)
        return mean, covariance

    def _quadratic(self, model_ppm, jitter_ppm):
        a, b, u, v = self._blocks(model_ppm, jitter_ppm)
        # Factor p(primary, companion) into p(primary) and p(companion | primary).
        slope = self.covariance_ppm2 / a
        conditional = b - slope * self.covariance_ppm2
        q = u**2 / a + (v - slope * u)**2 / conditional
        return q.sum(axis=-1), a * conditional

    def calculate_chi2(self, model_ppm, jitter_ppm=None):
        return self._quadratic(model_ppm, jitter_ppm)[0]

    def calculate_loglike(self, model_ppm, jitter_ppm=None):
        correction = 0.
        if self.baseline_sigma_ppm is not None:
            mean, covariance = self.conditional_offsets(model_ppm, jitter_ppm)
            model_ppm = model_ppm + np.repeat(mean, len(self.primary), axis=-1)
            # Complete the square at the conditional mean, avoiding the difference of two large quadratics.
            active = self.baseline_sigma_ppm > 0
            widths = self.baseline_sigma_ppm[active]
            active_cov = covariance[..., active, :][..., active]
            correction = (np.square(mean[..., active] / widths).sum(axis=-1)
                          + 2 * np.log(widths).sum() - np.linalg.slogdet(active_cov)[1])
        chi2, det = self._quadratic(model_ppm, jitter_ppm)
        return -0.5 * (chi2 + correction + np.log(det).sum(axis=-1) + len(self) * np.log(2 * np.pi))


class JointTransit(MultiplanetTransit):
    """ accepts the earlier depth coordinate when constructing a legacy retrieval """

    def get_description(self):
        """ retains the legacy constructor when serializing a dataset on its own """
        return dict(super().get_description(), legacy_depth=True)
