"""Tests for the pure functions in spartan.func."""

import numpy as np

from spartan import func


def test_distance_modulus_is_zero_at_10_pc():
    np.testing.assert_allclose(func.luminosity_distance_to_mu(10.0), 0.0, atol=1e-12)
    np.testing.assert_allclose(func.mu_to_luminosity_distance(0.0), 10.0, rtol=1e-12)


def test_distance_modulus_round_trip():
    mu = np.linspace(30.0, 46.0, 9)
    DL = func.mu_to_luminosity_distance(mu)
    np.testing.assert_allclose(func.luminosity_distance_to_mu(DL), mu, rtol=1e-12)
