"""Tests for the error-carrying sums in spartan.func.precision and their use in the likelihood."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from spartan.func import exact_products, precise_logsumexp, precise_sum, split, two_sum
from spartan.likelihood import selected_log_likelihood

RNG = np.random.default_rng(0)


def as_float64(hi, lo):
    return np.float64(hi) + np.float64(lo)


def test_two_sum_is_exact_in_float32():
    a = jnp.asarray(RNG.normal(0.0, 1e4, 1000), jnp.float32)
    b = jnp.asarray(RNG.normal(0.0, 1.0, 1000), jnp.float32)
    hi, lo = two_sum(a, b)
    assert hi.dtype == lo.dtype == jnp.float32
    np.testing.assert_array_equal(hi, a + b)
    np.testing.assert_array_equal(as_float64(hi, lo), np.float64(a) + np.float64(b))
    assert np.any(np.asarray(lo) != 0)


def test_split_keeps_a_float64_in_two_float32():
    hi, lo = split(-2406927.123456789, np.float32)
    assert hi.dtype == lo.dtype == np.float32
    np.testing.assert_allclose(as_float64(hi, lo), -2406927.123456789, rtol=1e-13)


@pytest.mark.parametrize("n", [1, 2, 7, 4096, 195565])
def test_precise_sum_float32(n):
    x = jnp.asarray(RNG.normal(-1.3, 1.0, n), jnp.float32)
    exact = np.sum(np.asarray(x, np.float64))
    hi, lo = jax.jit(precise_sum)(x)
    assert hi.dtype == lo.dtype == jnp.float32
    assert hi == np.float32(exact)  # correctly rounded
    np.testing.assert_allclose(as_float64(hi, lo), exact, rtol=1e-12, atol=1e-12)


def test_precise_sum_gradient_is_that_of_a_sum():
    x = jnp.asarray(RNG.normal(size=1001), jnp.float32)
    np.testing.assert_array_equal(jax.grad(lambda x: precise_sum(x)[0])(x), jnp.ones_like(x))


def test_precise_logsumexp_float32():
    x64 = RNG.normal(0.0, 5.0, 222317)
    x = jnp.asarray(x64, jnp.float32)
    q, r = jax.jit(precise_logsumexp)(x)
    assert q * 4096 == jnp.round(q * 4096) and abs(r) < 2e-4
    # r is held to a far smaller absolute error than a 32-bit q + r could be
    np.testing.assert_allclose(np.float64(q) + np.float64(r), logsumexp(np.float64(x)), atol=1e-7)
    expected = jax.grad(lambda x: jax.scipy.special.logsumexp(x))(x)
    np.testing.assert_allclose(
        jax.grad(lambda x: sum(precise_logsumexp(x)))(x), expected, rtol=1e-4
    )


def test_exact_products_float32():
    for n, q in [(195565, -1.84375), (2**24 - 1, 4095.0 + 4095 / 4096), (4096, 1 / 4096), (7, 0.0)]:
        products = np.asarray(jax.jit(exact_products)(n, jnp.float32(q)))
        assert products.dtype == np.float32
        np.testing.assert_array_equal(  # each product is exact
            products, [m * p for m in (n - n % 4096, n % 4096) for p in (round(q), q - round(q))]
        )
        assert products.astype(np.float64).sum() == n * q


def plain(terms, logw):
    """The same quantity with 64-bit numpy and plain sums."""
    terms, logw = np.asarray(terms, np.float64), np.asarray(logw, np.float64)
    return terms.sum() - len(terms) * (logsumexp(logw) - np.log(len(logw)))


@pytest.mark.parametrize("n", [100, 4096, 5000, 195565])
def test_selected_log_likelihood_matches_plain_formula(n):
    terms, logw = jnp.asarray(RNG.normal(-1.3, 1.0, n)), jnp.asarray(RNG.normal(0.0, 3.0, 7001))
    np.testing.assert_allclose(selected_log_likelihood(terms, logw), plain(terms, logw), rtol=1e-13)


def test_selected_log_likelihood_float32_resolves_small_differences():
    # Sizes and magnitudes of the full DR1 run: a total of about -2e5, which one 32-bit float
    # holds to 0.016, built from sums and a product by N that are each several times larger.
    terms = jnp.asarray(RNG.normal(-2.4, 1.0, 195565), jnp.float32)
    logw = jnp.asarray(RNG.normal(-1.8, 1.0, 222317), jnp.float32)
    f = jax.jit(selected_log_likelihood)
    errors = []
    for shift in np.linspace(0.0, 2e-5, 9):  # moves the total by up to ~8
        shifted = terms + jnp.float32(shift), logw - jnp.float32(shift)
        value = f(*shifted)
        assert value.dtype == jnp.float32
        errors.append(np.float64(value) - plain(*shifted))
    assert 1e5 < abs(plain(terms, logw)) < 2.6e5
    assert np.max(np.abs(errors)) < 0.02


def test_selected_log_likelihood_float32_with_offset():
    # With a constant near the total taken off, differences between parameter values come
    # out as accurate as the terms allow: far below the 0.016 spacing of floats at 2e5.
    terms = jnp.asarray(RNG.normal(-2.4, 1.0, 195565), jnp.float32)
    logw = jnp.asarray(RNG.normal(-1.8, 1.0, 222317), jnp.float32)
    f = jax.jit(selected_log_likelihood)
    offset = f(terms, logw)
    errors = []
    for shift in np.linspace(0.0, 2e-5, 9):
        shifted = terms + jnp.float32(shift), logw - jnp.float32(shift)
        value = f(*shifted, offset)
        assert value.dtype == jnp.float32 and abs(value) < 10
        errors.append(np.float64(value) - (plain(*shifted) - np.float64(offset)))
    assert np.ptp(errors) < 5e-3  # a constant error is no error in a difference
