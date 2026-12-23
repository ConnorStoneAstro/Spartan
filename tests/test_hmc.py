"""Tests for the blackjax HMC wrapper in spartan.hmc."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spartan import hmc_sampler, hmc_step_size_adaptation, hmc_window_adaptation

MEAN = jnp.array([3.0, -2.0])
COV = jnp.array([[1.0, 0.8], [0.8, 2.0]])
PRECISION = jnp.linalg.inv(COV)
NUM_SAMPLES, NUM_CHAINS, BURN_IN = 1000, 64, 100
SETTINGS = dict(step_size=0.5, inverse_mass_matrix=COV, num_integration_steps=3)


def gaussian_log_prob(x):
    d = x - MEAN
    return -0.5 * d @ PRECISION @ d


@pytest.fixture(scope="module")
def gaussian_run():
    """Chains on a correlated Gaussian, started away from its mean."""
    initial_state = jnp.zeros((NUM_CHAINS, 2))
    samples, logps, accepts = hmc_sampler(
        jax.random.key(0), initial_state, gaussian_log_prob, NUM_SAMPLES, **SETTINGS
    )
    return SimpleNamespace(
        initial_state=initial_state, samples=samples, logps=logps, accepts=accepts
    )


def test_output_shapes(gaussian_run):
    assert gaussian_run.samples.shape == (NUM_SAMPLES, NUM_CHAINS, 2)
    assert gaussian_run.logps.shape == (NUM_SAMPLES, NUM_CHAINS)
    assert gaussian_run.accepts.shape == (NUM_SAMPLES, NUM_CHAINS)
    assert gaussian_run.accepts.dtype == bool


def test_recovers_gaussian_moments(gaussian_run):
    flat = gaussian_run.samples[BURN_IN:].reshape(-1, 2)
    assert 0.6 < gaussian_run.accepts.mean() < 1.0
    np.testing.assert_allclose(flat.mean(0), MEAN, atol=0.05)
    np.testing.assert_allclose(jnp.cov(flat.T), COV, atol=0.08)


def test_samples_decorrelate_quickly(gaussian_run):
    # the point of HMC over MALA: neighbouring samples are close to independent
    x = gaussian_run.samples[BURN_IN:, :, 0] - MEAN[0]
    lag1 = jnp.mean(x[1:] * x[:-1]) / jnp.mean(x * x)
    assert abs(lag1) < 0.3


def test_logps_match_samples(gaussian_run):
    expected = jax.vmap(jax.vmap(gaussian_log_prob))(gaussian_run.samples)
    np.testing.assert_allclose(gaussian_run.logps, expected, rtol=1e-10, atol=1e-10)


def test_rejected_steps_repeat_previous_state(gaussian_run):
    previous = jnp.concatenate([gaussian_run.initial_state[None], gaussian_run.samples[:-1]])
    moved = jnp.any(gaussian_run.samples != previous, axis=-1)
    np.testing.assert_array_equal(moved, gaussian_run.accepts)


def test_reproducible_for_a_given_key():
    def run(seed):
        return hmc_sampler(
            jax.random.key(seed), jnp.zeros((4, 2)), gaussian_log_prob, 50, **SETTINGS
        )[0]

    np.testing.assert_array_equal(run(1), run(1))
    assert not np.array_equal(run(1), run(2))


def test_nan_log_prob_is_rejected():
    # Gamma(shape=2, scale=1): log_prob is NaN for x < 0, so chains must stay positive.
    samples, _, accepts = hmc_sampler(
        jax.random.key(0),
        jnp.ones((NUM_CHAINS, 1)),
        lambda x: jnp.sum(jnp.log(x) - x),
        NUM_SAMPLES,
        step_size=0.5,
        inverse_mass_matrix=2.0 * jnp.eye(1),
        num_integration_steps=3,
    )
    flat = samples[BURN_IN:].reshape(-1)
    assert jnp.all(jnp.isfinite(samples))
    assert jnp.all(samples > 0)
    np.testing.assert_allclose(flat.mean(), 2.0, atol=0.1)
    np.testing.assert_allclose(flat.var(), 2.0, atol=0.2)


def test_window_adaptation_tunes_each_chain():
    # One parameter 1e-4 wide, where blackjax's shrinkage toward 1e-3 times the identity
    # would swamp it without the change of coordinates, and a starting matrix 30 times too
    # wide in one direction and 30 times too narrow in the other.
    scale = jnp.array([1.0, 1e-4])
    mean, cov = MEAN * scale, COV * jnp.outer(scale, scale)
    precision = jnp.linalg.inv(cov)
    log_prob = lambda x: -0.5 * (x - mean) @ precision @ (x - mean)
    start = jnp.diag(jnp.array([30.0, 1 / 30]) ** 2) * jnp.outer(scale, scale)
    samples, logps, accepts, step_size, matrix = hmc_window_adaptation(
        jax.random.key(0), jnp.tile(mean, (8, 1)), log_prob, 500, 0.5, start, 3
    )
    assert samples.shape == (500, 8, 2) and logps.shape == accepts.shape == (500, 8)
    assert step_size.shape == (8,) and matrix.shape == (8, 2, 2)
    np.testing.assert_allclose(logps, jax.vmap(jax.vmap(log_prob))(samples), rtol=1e-8)
    # the tuned matrices match the target to within sampling noise, in its own units
    L = jnp.linalg.cholesky(cov)
    whitened = jnp.linalg.solve(L, jnp.linalg.solve(L, matrix).swapaxes(1, 2))
    assert jnp.all((jnp.linalg.eigvalsh(whitened) > 1 / 3) & (jnp.linalg.eigvalsh(whitened) < 3))

    # sampling on with each chain's own settings
    samples, _, accepts = hmc_sampler(
        jax.random.key(1), samples[-1], log_prob, 1000, step_size, matrix, 3
    )
    assert 0.6 < accepts.mean() < 1.0
    flat = samples.reshape(-1, 2)
    np.testing.assert_allclose(flat.mean(0) / scale, MEAN, atol=0.1)
    np.testing.assert_allclose(jnp.cov(flat.T) / jnp.outer(scale, scale), COV, atol=0.15)


def test_step_size_adaptation_reaches_the_target_acceptance():
    # from step sizes 20 times too small and 4 times too large for this Gaussian
    start = jnp.tile(MEAN, (8, 1))
    initial = jnp.array([0.05] * 4 + [8.0] * 4)
    samples, logps, accepts, step_size = hmc_step_size_adaptation(
        jax.random.key(0), start, gaussian_log_prob, 300, initial, COV, 3
    )
    assert samples.shape == (300, 8, 2) and logps.shape == accepts.shape == (300, 8)
    np.testing.assert_allclose(logps, jax.vmap(jax.vmap(gaussian_log_prob))(samples), rtol=1e-8)
    assert step_size.shape == (8,) and step_size.max() < 1.5 * step_size.min()
    _, _, accepts = hmc_sampler(
        jax.random.key(1), samples[-1], gaussian_log_prob, 1000, step_size, COV, 3
    )
    assert 0.6 < accepts.mean() < 1.0
