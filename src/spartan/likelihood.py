import caskade as ck
import jax.numpy as jnp
import jax

from spartan.cosmology import Cosmology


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
        logw = self.import_weights()
        logP_S_C = jax.scipy.special.logsumexp(logw) - jnp.log(self.fiducial_z.shape[0])
        return logP_S_C

    @ck.forward
    def log_likelihood(self, alpha, beta, M0, Mstd):
        mu_model = jax.vmap(self.cosmology.distance_modulus)(self.spec_z)

        A = jnp.array([[-alpha, beta], [1.0, 0.0], [0.0, 1.0]])  # true (x1, c) -> (mB, x1, c)
        e = jnp.array([1.0, 0.0, 0.0])
        mean = A @ self.pop_mean + (mu_model + M0)[:, None] * e  # (N, 3)
        cov = self.salt_cov + A @ self.pop_cov @ A.T + Mstd**2 * jnp.outer(e, e)
        logpdf = jax.scipy.stats.multivariate_normal.logpdf
        ll = jnp.sum(jax.vmap(logpdf)(self.salt_fit, mean, cov))

        logP_S_C = self.spec_z.shape[0] * self.logP_S_C()

        return ll - logP_S_C

    @ck.forward
    def neg_log_likelihood(self):
        return -self.log_likelihood()
