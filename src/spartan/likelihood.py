from typing import Callable
from abc import abstractmethod
import caskade as ck
import jax.numpy as jnp
import jax
from jaxtyping import PyTree
import cosmographi as cg


class SpartanLikelihood(ck.Module):
    def __init__(
        self,
        cosmology: cg.Cosmology,
        ll_fn: Callable,
        ll_fn_args: PyTree,
        z_min: float = 0.001,
        z_max: float = 2.0,
        z_steps: int = 1000,
    ):
        super().__init__()
        self.cosmology = cosmology
        self.ll_fn = ll_fn  # f(z-mu vec, args) -> log_likelihood
        self.ll_fn_args = ll_fn_args  # PyTree, elements vectorized on first axis
        n_sn = [x.shape[0] for x in jax.tree.leaves(ll_fn_args)]
        assert all(
            n_sn[0] == n for n in n_sn
        ), "All elements in ll_fn_args must have the same length first dimension"
        self.n_sn = n_sn[0]
        self.z_min = z_min
        self.z_max = z_max
        self.z_steps = z_steps
        self.vll_fn = jax.jit(jax.vmap(jax.vmap(self.ll_fn, in_axes=(None, 0)), in_axes=(0, None)))

    @abstractmethod
    def logP_S_C(self):
        """Return the log marginal probability of the selection given cosmology."""
        pass

    @ck.forward
    def log_likelihood(self):
        z_model = jnp.linspace(self.z_min, self.z_max, self.z_steps)
        mu_model = jax.vmap(self.cosmology.distance_modulus)(z_model)
        ll = self.vll_fn(jnp.stack((z_model, mu_model), axis=1), self.ll_fn_args)
        ll = jnp.sum(jax.scipy.special.logsumexp(ll, axis=0))

        logP_S_C = self.n_sn * self.logP_S_C()

        return ll - logP_S_C

    @ck.forward
    def neg_log_likelihood(self):
        return -self.log_likelihood()


class SpartanLikelihood_specz(ck.Module):
    def __init__(
        self,
        cosmology: cg.Cosmology,
        spec_z: jnp.ndarray,  # observed redshifts of the supernovae
        mu_mean: jnp.ndarray,  # mean of the observed distance modulus per SN
        mu_var: jnp.ndarray,  # variance of the observed distance modulus per SN
        M0: float,  # Avg absolute magnitude of the supernovae
        model_M_scat: float,  # scatter of the true absolute magnitude of the sim SN
        fiducial_M_scat: float,  # fiducial scatter of the true absolute magnitude of the sim SN
        fiducial_true_M_abs: jnp.ndarray,  # fiducial true absolute magnitude of the sim SN
        fiducial_true_z: jnp.ndarray,  # fiducial true redshift of the sim SN
        fiducial_true_mu: jnp.ndarray,  # fiducial true distance modulus of the sim SN
    ):
        super().__init__()
        self.cosmology = cosmology
        self.spec_z = spec_z
        self.mu_mean = mu_mean
        self.mu_var = mu_var

        # Selection function quantities
        self.M0 = M0
        self.model_M_scat = model_M_scat
        self.fiducial_true_z = fiducial_true_z
        self.fiducial_true_mu = fiducial_true_mu
        self.fiducial_true_M_abs = fiducial_true_M_abs
        self.import_denom = -0.5 * (fiducial_true_M_abs - M0) ** 2 / fiducial_M_scat**2

    @ck.forward
    def logP_S_C(self):
        """Return the log marginal probability of the selection given cosmology."""
        mu_model = jax.vmap(self.cosmology.distance_modulus)(self.fiducial_true_z)
        import_numer = (
            -0.5
            * (self.fiducial_true_mu - mu_model + self.fiducial_true_M_abs - self.M0) ** 2
            / self.model_M_scat**2
        )
        logP_S_C = jax.scipy.special.logsumexp(import_numer - self.import_denom) - jnp.log(
            mu_model.shape[0]
        )
        return logP_S_C

    @ck.forward
    def log_likelihood(self):
        mu_model = jax.vmap(self.cosmology.distance_modulus)(self.spec_z)
        ll = -0.5 * jnp.sum(((self.mu_mean - mu_model) ** 2) / (self.mu_var + self.model_M_scat**2))

        logP_S_C = self.spec_z.shape[0] * self.logP_S_C()

        return ll - logP_S_C

    @ck.forward
    def neg_log_likelihood(self):
        return -self.log_likelihood()


class SpartanLikelihood_specz_AB(ck.Module):
    def __init__(
        self,
        cosmology: cg.Cosmology,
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
        self.pop_cov = jnp.array([[1.0, 0.0], [0.0, 0.1]])  # fiducial covariance of (x1, c)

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
