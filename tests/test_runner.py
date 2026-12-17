"""End-to-end run of run_spartan and the diagnostic plots on a small synthetic survey."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

import spartan

CONFIG = dict(M0=-19.3, alpha=0.17, beta=3.12, M_abs_scatter=0.5)
NUM_SAMPLES, NUM_CHAINS = 20, 4
PARAM_NAMES = ["Omega_m", "w0", "wa", "alpha", "beta"]


def simulate(seed, num_sim, M_abs_scatter):
    """Truth table of simulated supernovae and the SALT-like fits of those brighter than 22.5 mag."""
    rng = np.random.default_rng(seed)
    cosmology = spartan.Cosmology(H0=73.0, Omega_m=0.3)
    # ids in shuffled order, so that a fit can only find its truth row through its id
    truth = pd.DataFrame(
        {"id": rng.permutation(num_sim), "redshift": rng.uniform(0.05, 0.8, num_sim)}
    )
    truth["true_mu"] = np.asarray(
        jax.vmap(cosmology.distance_modulus)(jnp.asarray(truth["redshift"]))
    )
    truth["true_M_abs"] = rng.normal(CONFIG["M0"], M_abs_scatter, num_sim)
    truth["true_x1"] = rng.normal(0.0, 1.0, num_sim)
    truth["true_c"] = rng.normal(0.0, 0.1, num_sim)
    mB = (
        truth["true_mu"]
        + truth["true_M_abs"]
        - CONFIG["alpha"] * truth["true_x1"]
        + CONFIG["beta"] * truth["true_c"]
    )

    err_mB, err_x1, err_c = 0.05, 0.1, 0.02
    fits = pd.DataFrame(
        {
            "id": truth["id"],
            "redshift": truth["redshift"],
            "fit_mB": mB + rng.normal(0.0, err_mB, num_sim),
            "fit_x1": truth["true_x1"] + rng.normal(0.0, err_x1, num_sim),
            "fit_c": truth["true_c"] + rng.normal(0.0, err_c, num_sim),
        }
    )
    fits["fit_x0"] = 10 ** (-0.4 * (fits["fit_mB"] - 10.635))
    fits["cov_x0_x0"] = (err_mB * fits["fit_x0"] * np.log(10) / 2.5) ** 2
    fits["cov_x1_x1"] = err_x1**2
    fits["cov_c_c"] = err_c**2
    fits[["cov_x0_x1", "cov_x0_c", "cov_x1_c"]] = 0.0
    return truth, fits[fits["fit_mB"] < 22.5]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    path = tmp_path_factory.mktemp("survey")
    cal_truth, cal_fits = simulate(0, 3000, CONFIG["M_abs_scatter"])
    _, trial_fits = simulate(1, 1000, 0.1)
    # the files of two spartan-lcl-simulations runs, which are written without an index
    cal_truth.to_parquet(path / "simulated_lightcurves.parquet", index=False)
    cal_fits.to_parquet(path / "selected_lc_fits.parquet", index=False)
    trial_fits.to_parquet(path / "trial_selected_lc_fits.parquet", index=False)
    (path / "run_plan.yaml").write_text(yaml.safe_dump({"config": {"population": CONFIG}}))
    result = spartan.run_spartan(
        path / "simulated_lightcurves.parquet",
        path / "selected_lc_fits.parquet",
        path / "run_plan.yaml",
        path / "trial_selected_lc_fits.parquet",
        num_samples=NUM_SAMPLES,
    )
    result["calibration_selected_ids"] = set(cal_fits["id"])
    return result


def test_run_spartan_outputs(result):
    D = len(PARAM_NAMES)
    assert result["param_names"] == PARAM_NAMES
    assert result["samples"].shape == (NUM_SAMPLES, NUM_CHAINS, D)
    assert result["logps"].shape == result["accepts"].shape == (NUM_SAMPLES, NUM_CHAINS)
    assert result["initial_params"].shape == (D,)
    assert result["sys_cov"].shape == (D, D)
    assert np.all(np.isfinite(result["samples"]))
    assert np.all(np.isfinite(result["logps"]))
    assert np.all(np.isfinite(result["sys_cov"]))
    assert 1 < result["ess_at_map"] <= len(result["calibration_selected_ids"])


def test_calibration_matched_by_id(result):
    cal, likelihood = result["calibration"], result["posterior"].likelihood
    selected = cal[cal["selected"]]
    assert set(selected["id"]) == result["calibration_selected_ids"]
    # the truth handed to the likelihood is that of the selected supernovae
    np.testing.assert_allclose(
        np.sort(likelihood.fiducial_z), np.sort(selected["redshift"]), rtol=1e-6
    )
    assert result["sim_config"]["population"] == CONFIG


@pytest.mark.parametrize("plot", ["corner_plot", "chains_plot", "hubble_diagram"])
def test_diagnostic_plots(result, plot):
    assert isinstance(getattr(spartan.diagnostics, plot)(result), Figure)


def test_corner_plot_sys_cov_markers(result):
    D = len(result["param_names"])
    orange = to_rgba(spartan.diagnostics.COL["calibration"])

    def markers(**kwargs):
        fig = spartan.diagnostics.corner_plot({**result, **kwargs.pop("override", {})}, **kwargs)
        return [line for ax in fig.axes for line in ax.lines if to_rgba(line.get_color()) == orange]

    lines = markers()
    assert len(lines) == D * (D + 1) // 2  # one bar per parameter, one ellipse per pair
    assert markers(show_sys_cov=False) == []
    assert markers(override={"sys_cov": None}) == []  # a run without the bootstrap

    # the bar in the first column spans +/- 1 sigma, as wide as the ellipse below it
    sigma = np.sqrt(result["sys_cov"][0, 0])
    bar, ellipse = lines[0].get_xdata(), lines[1].get_xdata()
    np.testing.assert_allclose(bar[1] - bar[0], 2 * sigma, rtol=1e-5)
    np.testing.assert_allclose([ellipse.min(), ellipse.max()], bar, rtol=1e-3)

    # markers must not move the axis limits that corner chose
    plain = spartan.diagnostics.corner_plot(result, show_sys_cov=False)
    marked = spartan.diagnostics.corner_plot(result)
    for a, b in zip(plain.axes, marked.axes):
        assert a.get_xlim() == b.get_xlim() and a.get_ylim() == b.get_ylim()
