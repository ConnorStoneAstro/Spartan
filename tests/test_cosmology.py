"""Compare spartan.Cosmology against astropy's w0waCDM."""

import numpy as np
import pytest
from astropy.cosmology import w0waCDM

from spartan import Cosmology

H0 = 70.0
REDSHIFTS = (0.01, 0.1, 0.5, 1.0, 2.0)

# Tcmb0 > 0 switches on photon radiation in astropy; Omega_r is then matched to it.
CASES = {
    "flat_lcdm": dict(Omega_m=0.3),
    "flat_wcdm": dict(Omega_m=0.3, w0=-0.8),
    "flat_w0wa_negative": dict(Omega_m=0.3, w0=-0.8, wa=-0.8),
    "flat_w0wa_positive": dict(Omega_m=0.25, w0=-1.1, wa=0.5),
    "open_w0wa": dict(Omega_m=0.3, Omega_k=0.05, w0=-0.9, wa=-0.4),
    "closed_w0wa": dict(Omega_m=0.35, Omega_k=-0.05, w0=-0.9, wa=0.3),
    "radiation_w0wa": dict(Omega_m=0.3, w0=-0.9, wa=-0.4, Tcmb0=2.725),
}

# spartan method, astropy method. Units agree: km/s/Mpc, Mpc, mag, Mpc^3/sr.
QUANTITIES = (
    ("H", "H"),
    ("comoving_distance", "comoving_distance"),
    ("transverse_comoving_distance", "comoving_transverse_distance"),
    ("luminosity_distance", "luminosity_distance"),
    ("angular_diameter_distance", "angular_diameter_distance"),
    ("distance_modulus", "distmod"),
    ("differential_comoving_volume", "differential_comoving_volume"),
)


@pytest.fixture(params=CASES, scope="module")
def cosmologies(request):
    """The same cosmology as a spartan Cosmology and an astropy w0waCDM."""
    case = dict(CASES[request.param])
    Tcmb0 = case.pop("Tcmb0", 0.0)
    Omega_m = case["Omega_m"]
    Omega_k = case.get("Omega_k", 0.0)
    w0 = case.get("w0", -1.0)
    wa = case.get("wa", 0.0)

    # Photon density depends only on H0 and Tcmb0; Neff=0 leaves out neutrinos.
    Omega_r = w0waCDM(H0, Omega_m, 0.7, Tcmb0=Tcmb0, Neff=0).Ogamma0
    reference = w0waCDM(
        H0, Omega_m, 1.0 - Omega_m - Omega_k - Omega_r, w0=w0, wa=wa, Tcmb0=Tcmb0, Neff=0
    )
    assert np.isclose(reference.Ok0, Omega_k, atol=1e-12)

    return Cosmology(H0=H0, Omega_r=Omega_r, **case), reference


@pytest.mark.parametrize("spartan_name, astropy_name", QUANTITIES)
def test_matches_astropy(cosmologies, spartan_name, astropy_name):
    cosmology, reference = cosmologies
    ours = [float(getattr(cosmology, spartan_name)(z)) for z in REDSHIFTS]
    theirs = getattr(reference, astropy_name)(np.array(REDSHIFTS)).value
    np.testing.assert_allclose(ours, theirs, rtol=1e-9)


def test_H_accepts_redshift_array(cosmologies):
    cosmology, reference = cosmologies
    z = np.linspace(0.0, 2.0, 50)
    np.testing.assert_allclose(np.asarray(cosmology.H(z)), reference.H(z).value, rtol=1e-12)
