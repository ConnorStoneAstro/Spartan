"""Tests for the MALA sampler in spartan.mala."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spartan import mala_sampler

MEAN = jnp.array([3.0, -2.0])
COV = jnp.array([[1.0, 0.8], [0.8, 2.0]])
PRECISION = jnp.linalg.inv(COV)
NUM_SAMPLES, NUM_CHAINS, BURN_IN = 3000, 64, 500


def gaussian_log_prob(x):
    d = x - MEAN
    return -0.5 * d @ PRECISION @ d


@pytest.fixture(scope="module")
def gaussian_run():
    """Chains on a correlated Gaussian, started away from its mean."""
    initial_state = jnp.zeros((NUM_CHAINS, 2))
    samples, logps, accepts = mala_sampler(
        jax.random.key(0),
        initial_state,
        gaussian_log_prob,
        num_samples=NUM_SAMPLES,
        epsilon=0.9,
        mass_matrix=COV,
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
    assert 0.3 < gaussian_run.accepts.mean() < 0.99
    np.testing.assert_allclose(flat.mean(0), MEAN, atol=0.05)
    np.testing.assert_allclose(jnp.cov(flat.T), COV, atol=0.08)


def test_logps_match_samples(gaussian_run):
    expected = jax.vmap(jax.vmap(gaussian_log_prob))(gaussian_run.samples)
    np.testing.assert_allclose(gaussian_run.logps, expected, rtol=1e-10, atol=1e-10)


def test_rejected_steps_repeat_previous_state(gaussian_run):
    previous = jnp.concatenate([gaussian_run.initial_state[None], gaussian_run.samples[:-1]])
    moved = jnp.any(gaussian_run.samples != previous, axis=-1)
    np.testing.assert_array_equal(moved, gaussian_run.accepts)


def test_reproducible_for_a_given_key():
    def run(seed):
        return mala_sampler(
            jax.random.key(seed), jnp.zeros((4, 2)), gaussian_log_prob, 50, 0.9, COV
        )[0]

    np.testing.assert_array_equal(run(1), run(1))
    assert not np.array_equal(run(1), run(2))


def test_samples_keep_initial_state_dtype():
    samples, _, _ = mala_sampler(
        jax.random.key(0), jnp.zeros((4, 2), dtype=jnp.float32), gaussian_log_prob, 10, 0.9, COV
    )
    assert samples.dtype == jnp.float32


def test_nan_log_prob_is_rejected():
    # Gamma(shape=2, scale=1): log_prob is NaN for x < 0, so chains must stay positive.
    samples, _, accepts = mala_sampler(
        jax.random.key(0),
        jnp.ones((NUM_CHAINS, 1)),
        lambda x: jnp.sum(jnp.log(x) - x),
        num_samples=NUM_SAMPLES,
        epsilon=0.9,
        mass_matrix=2.0 * jnp.eye(1),
    )
    flat = samples[BURN_IN:].reshape(-1)
    assert jnp.all(jnp.isfinite(samples))
    assert jnp.all(samples > 0)
    assert 0.3 < accepts.mean() < 0.99
    np.testing.assert_allclose(flat.mean(), 2.0, atol=0.05)
    np.testing.assert_allclose(flat.var(), 2.0, atol=0.1)
