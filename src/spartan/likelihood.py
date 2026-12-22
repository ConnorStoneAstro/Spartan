import caskade as ck
import jax.numpy as jnp
import jax
import numpy as np

from spartan.cosmology import Cosmology
from spartan.func.precision import exact_products, precise_logsumexp, precise_sum, split


def selected_log_likelihood(terms, logw, offset=0.0):
    """
    Log likelihood of N selected supernovae, ``sum(terms) - N * log P(S|C)``, where
    ``log P(S|C) = logsumexp(logw) - log(J)`` comes from J calibration log weights, minus
    the constant ``offset``.

    For 10^5 supernovae the total is of order 10^5 while differences of 0.01 between
    parameter values matter, which is more than a 32-bit float holds. So every large piece
    is kept exactly, as a (value, rounding error) pair, and the total is rounded once, after
    ``offset`` is taken off: with an offset near the total, what is returned is small and a
    32-bit float holds it to 1e-5 or better.
    """
    N, J = terms.shape[0], logw.shape[0]
    q, r = precise_logsumexp(logw)
    pieces = [
        *precise_sum(terms),
        *(-product for product in exact_products(N, q)),
        -N * r,  # r is of order 1e-4, so this rounded product is good to 1e-5
        *split(N * np.log(J), terms.dtype),
        -jnp.asarray(offset, terms.dtype),
    ]
    return precise_sum(jnp.stack(pieces))[0]


class SpartanLikelihood(ck.Module):
    def __init__(
        self,
        cosmology: Cosmology,
        spec_z: jnp.ndarray,  # observed redshifts of the supernovae
        salt_fit: jnp.ndarray,  # mean values for (mb, x1, c) shape (N, 3)
        salt_cov: jnp.ndarray,  # covariance matrix for (mb, x1, c) per SN, shape (N, 3, 3)
        M0: float,  # Avg absolute magnitude of the supernovae
        model_M_std: float,  # scatter of the true absolute magnitude of the sim SN
        fiducial_M_scat: float,  # fiducial scatter of the true absolute magnitude of the sim SN
        fiducial_M_abs: jnp.ndarray,  # fiducial true absolute magnitude of the sim SN
        fiducial_z: jnp.ndarray,  # fiducial true redshift of the sim SN
        fiducial_mu: jnp.ndarray,  # fiducial true distance modulus of the sim SN
        fiducial_x1: jnp.ndarray,  # fiducial true x1 of the sim SN
        fiducial_c: jnp.ndarray,  # fiducial true c of the sim SN
        fiducial_alpha: float,  # fiducial alpha parameter
        fiducial_beta: float,  # fiducial beta parameter
    ):
        super().__init__()
        self.cosmology = cosmology
        self.spec_z = spec_z
        self.salt_fit = salt_fit
        self.salt_cov = salt_cov
        self.pop_mean = jnp.array([0.0, 0.0])  # fiducial mean of (x1, c)
        self.pop_cov = jnp.array([[1.0, 0.0], [0.0, 0.1**2]])  # fiducial covariance of (x1, c)
        # Constant taken off the log likelihood. Set it near the log likelihood of the region
        # being sampled, so that 32-bit floats resolve small differences between points.
        self.offset = 0.0

        # Define parameters
        self.alpha = ck.Param("alpha", 0.17, shape=())
        self.beta = ck.Param("beta", 3.12, shape=())
        self.M0 = ck.Param("M0", M0, shape=())
        self.Mstd = ck.Param("Mstd", model_M_std, shape=())

        # Selection function quantities
        self.fiducial_z = fiducial_z
        self.fiducial_mu = fiducial_mu
        self.fiducial_M_abs = fiducial_M_abs
        self.fiducial_x1 = fiducial_x1
        self.fiducial_c = fiducial_c
        self.fiducial_alpha = fiducial_alpha
        self.fiducial_beta = fiducial_beta
        self.import_denom = -0.5 * (fiducial_M_abs - M0) ** 2 / fiducial_M_scat**2

    @ck.forward
    def import_weights(self, alpha, beta, M0, Mstd):
        mu_model = jax.vmap(self.cosmology.distance_modulus)(self.fiducial_z)
        import_numer = (
            -0.5
            * (
                self.fiducial_mu
                + self.fiducial_M_abs
                - self.fiducial_alpha * self.fiducial_x1
                + self.fiducial_beta * self.fiducial_c
                - (mu_model + M0 - alpha * self.fiducial_x1 + beta * self.fiducial_c)
            )
            ** 2
            / Mstd**2
        ) - jnp.log(Mstd)
        logw = import_numer - self.import_denom
        return logw

    @ck.forward
    def ESS(self):
        """Return the log marginal probability of the selection given cosmology."""
        logw = self.import_weights()
        ess = jnp.exp(2 * jax.scipy.special.logsumexp(logw) - jax.scipy.special.logsumexp(2 * logw))
        return ess

    @ck.forward
    def logP_S_C(self):
        """Return the log marginal probability of the selection given cosmology."""
        q, r = precise_logsumexp(self.import_weights())
        return q + r - jnp.log(self.fiducial_z.shape[0])

    @ck.forward
    def log_likelihood(self, alpha, beta, M0, Mstd):
        mu_model = jax.vmap(self.cosmology.distance_modulus)(self.spec_z)

        A = jnp.array([[-alpha, beta], [1.0, 0.0], [0.0, 1.0]])  # true (x1, c) -> (mB, x1, c)
        e = jnp.array([1.0, 0.0, 0.0])
        mean = A @ self.pop_mean + (mu_model + M0)[:, None] * e  # (N, 3)
        cov = self.salt_cov + A @ self.pop_cov @ A.T + Mstd**2 * jnp.outer(e, e)
        logpdf = jax.scipy.stats.multivariate_normal.logpdf
        terms = jax.vmap(logpdf)(self.salt_fit, mean, cov)
        return selected_log_likelihood(terms, self.import_weights(), self.offset)

    @ck.forward
    def neg_log_likelihood(self):
        return -self.log_likelihood()
