"""Tests for the quadrature helpers in spartan.integration."""

import jax.numpy as jnp
import jax.scipy.stats as jstats
import numpy as np
import pytest
from scipy import integrate, stats

from spartan.integration import (
    gauss_rescale_integrate,
    log_gauss_rescale_integrate,
    log_quad,
    mid,
    midpoints,
    quad,
    simps,
)


def unit_gauss_integral(a, b):
    """Integral of exp(-x^2 / 2) from a to b."""
    return np.sqrt(2 * np.pi) * (stats.norm.cdf(b) - stats.norm.cdf(a))


# A narrow peak inside a wide interval, and a broader Gaussian used to rescale the coordinate.
PEAK = dict(loc=3.0, scale=0.01)
RESCALE = dict(mu=3.002, sigma=0.02)
PEAK_LIMITS = (0.0, 10.0)
PEAK_INTEGRAL = stats.norm.cdf(PEAK_LIMITS[1], **PEAK) - stats.norm.cdf(PEAK_LIMITS[0], **PEAK)


def test_midpoints():
    np.testing.assert_allclose(midpoints(0.0, 1.0, 4), [0.125, 0.375, 0.625, 0.875])
    np.testing.assert_allclose(midpoints(2.0, 5.0, 3), [2.5, 3.5, 4.5])


def test_mid_exact_for_linear():
    np.testing.assert_allclose(mid(lambda x: 3 * x + 1, -1.0, 2.0, n=7), 7.5, rtol=1e-12)


def test_mid_converges():
    np.testing.assert_allclose(mid(jnp.sin, 0.0, np.pi, n=1000), 2.0, rtol=1e-5)


def test_quad_exact_for_polynomial():
    # n-point Gauss-Legendre is exact up to degree 2n - 1.
    poly = np.polynomial.Polynomial([-1.0, 2.0, 0.0, 0.0, -3.0, 0.0, 0.0, 1.0])
    a, b = -1.0, 2.0
    expected = poly.integ()(b) - poly.integ()(a)
    np.testing.assert_allclose(quad(poly, a, b, n=4), expected, rtol=1e-12)


def test_quad_matches_scipy():
    expected, _ = integrate.quad(lambda x: np.exp(-x) * np.sin(3 * x), 0.0, 4.0, epsabs=1e-14)
    ours = quad(lambda x: jnp.exp(-x) * jnp.sin(3 * x), 0.0, 4.0)
    np.testing.assert_allclose(ours, expected, rtol=1e-12)


def test_quad_args():
    f = lambda scale, x, offset: scale * x**2 + offset
    np.testing.assert_allclose(quad(f, 0.0, 3.0, args=(2.0, 3.0), argnum=1), 27.0, rtol=1e-12)


def test_log_quad():
    a, b = -2.0, 3.0
    ours = log_quad(lambda x: -0.5 * x**2, a, b)
    np.testing.assert_allclose(ours, np.log(unit_gauss_integral(a, b)), rtol=1e-12)


def test_log_quad_no_underflow():
    # exp(-2000) underflows, so this can only be done in log space.
    a, b = -2.0, 3.0
    ours = log_quad(lambda x: -0.5 * x**2 - 2000.0, a, b)
    np.testing.assert_allclose(ours, np.log(unit_gauss_integral(a, b)) - 2000.0, rtol=1e-12)


def test_log_quad_args():
    log_f = lambda x, offset: -0.5 * x**2 + offset
    ours = log_quad(log_f, -2.0, 3.0, args=(1.5,), argnum=0)
    np.testing.assert_allclose(ours, np.log(unit_gauss_integral(-2.0, 3.0)) + 1.5, rtol=1e-12)


def test_gauss_rescale_exact_for_matching_gaussian():
    # The rescaled integrand is constant, so even a few points give the answer.
    mu, sigma, a, b = 0.5, 2.0, -1.0, 4.0
    f = lambda x: jstats.norm.pdf(x, loc=mu, scale=sigma)
    expected = stats.norm.cdf(b, mu, sigma) - stats.norm.cdf(a, mu, sigma)
    ours = gauss_rescale_integrate(f, a, b, mu, sigma, n=3)
    np.testing.assert_allclose(ours, expected, rtol=1e-12)


def test_gauss_rescale_resolves_narrow_peak():
    f = lambda x: jstats.norm.pdf(x, **PEAK)
    ours = gauss_rescale_integrate(f, *PEAK_LIMITS, **RESCALE)
    np.testing.assert_allclose(ours, PEAK_INTEGRAL, rtol=1e-10)
    # Plain quadrature with the same number of points misses the peak.
    assert abs(quad(f, *PEAK_LIMITS) - PEAK_INTEGRAL) > 0.1


def test_gauss_rescale_args():
    f = lambda amplitude, x: amplitude * jstats.norm.pdf(x, **PEAK)
    ours = gauss_rescale_integrate(f, *PEAK_LIMITS, **RESCALE, args=(2.5,), argnum=1)
    np.testing.assert_allclose(ours, 2.5 * PEAK_INTEGRAL, rtol=1e-10)


def test_log_gauss_rescale_resolves_narrow_peak():
    log_f = lambda x: jstats.norm.logpdf(x, **PEAK)
    ours = log_gauss_rescale_integrate(log_f, *PEAK_LIMITS, **RESCALE)
    np.testing.assert_allclose(ours, np.log(PEAK_INTEGRAL), atol=1e-10)


def test_log_gauss_rescale_no_underflow_and_args():
    log_f = lambda x, offset: jstats.norm.logpdf(x, **PEAK) + offset
    ours = log_gauss_rescale_integrate(log_f, *PEAK_LIMITS, **RESCALE, args=(-2000.0,), argnum=0)
    np.testing.assert_allclose(ours, np.log(PEAK_INTEGRAL) - 2000.0, rtol=1e-12)


def test_simps_exact_for_cubic():
    x = np.linspace(-1.0, 2.0, 5)
    poly = np.polynomial.Polynomial([1.0, -2.0, 0.5, 3.0])
    expected = poly.integ()(x[-1]) - poly.integ()(x[0])
    np.testing.assert_allclose(simps(jnp.asarray(poly(x)), x[1] - x[0]), expected, rtol=1e-12)


def test_simps_matches_scipy():
    x = np.linspace(0.0, 4.0, 101)
    y = np.exp(-x) * np.sin(3 * x)
    expected = integrate.simpson(y, x=x)
    np.testing.assert_allclose(simps(jnp.asarray(y), x[1] - x[0]), expected, rtol=1e-12)


def test_simps_rejects_even_number_of_points():
    with pytest.raises(ValueError, match="odd number of points"):
        simps(jnp.ones(4), 0.1)
