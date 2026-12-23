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
from spartan.runner import fit_straightening

CONFIG = dict(M0=-19.3, alpha=0.17, beta=3.12, M_abs_scatter=0.5)
TRIAL_CONFIG = {  # no wa: a cosmology class without it
    "cosmology": {"class": "FlatwCDM", "params": {"H0": 73.0, "Om0": 0.3, "w0": -1.0}},
    "population": {**CONFIG, "M_abs_scatter": 0.1},
}
TRUTH = [0.3, -1.0, 0.0, 0.17, 3.12]
NUM_SAMPLES, NUM_BURNIN, NUM_CHAINS = 100, 60, 4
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
    # 3000 would leave beta 0.065 of calibration noise, above the posterior width
    cal_truth, cal_fits = simulate(0, 30000, CONFIG["M_abs_scatter"])
    _, trial_fits = simulate(1, 1000, 0.1)
    # the files of two spartan-lcl-simulations runs, which are written without an index
    cal_truth.to_parquet(path / "simulated_lightcurves.parquet", index=False)
    cal_fits.to_parquet(path / "selected_lc_fits.parquet", index=False)
    trial_fits.to_parquet(path / "trial_selected_lc_fits.parquet", index=False)
    (path / "run_plan.yaml").write_text(yaml.safe_dump({"config": {"population": CONFIG}}))
    (path / "trial_run_plan.yaml").write_text(yaml.safe_dump({"config": TRIAL_CONFIG}))
    result = spartan.run_spartan(
        path / "simulated_lightcurves.parquet",
        path / "selected_lc_fits.parquet",
        path / "run_plan.yaml",
        path / "trial_selected_lc_fits.parquet",
        path / "trial_run_plan.yaml",
        num_samples=NUM_SAMPLES,
        num_burnin=NUM_BURNIN,
    )
    result["calibration_selected_ids"] = set(cal_fits["id"])
    return result


def test_run_spartan_outputs(result):
    D = len(PARAM_NAMES)
    assert result["param_names"] == PARAM_NAMES
    assert result["samples"].shape == (NUM_SAMPLES, NUM_CHAINS, D)
    assert result["logps"].shape == result["accepts"].shape == (NUM_SAMPLES, NUM_CHAINS)
    assert result["burnin_samples"].shape == (NUM_BURNIN, NUM_CHAINS, D)
    assert result["burnin_logps"].shape == (NUM_BURNIN, NUM_CHAINS)
    assert result["burnin_accepts"].shape == (NUM_BURNIN, NUM_CHAINS)
    assert result["step_size"].shape == (NUM_CHAINS,)
    assert result["inverse_mass_matrix"].shape == (NUM_CHAINS, D, D)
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


def test_sampling_follows_burnin(result):
    # the chains carry on from the last burn-in state: a rejected first step repeats it
    first, last_burnin = result["samples"][0], result["burnin_samples"][-1]
    stayed = np.all(np.asarray(first == last_burnin), axis=-1)
    np.testing.assert_array_equal(stayed, ~np.asarray(result["accepts"][0]))
    # loose: 30 steps per burn-in stage is too short to tune well (test_hmc checks the tuning)
    assert result["burnin_accepts"].mean() > 0.5 and result["accepts"].mean() > 0.2


def test_recovers_simulated_parameters(result):
    flat = np.asarray(result["samples"]).reshape(-1, len(PARAM_NAMES))
    total = np.sqrt(flat.var(0) + np.diag(np.asarray(result["sys_cov"])))
    mean, std = dict(zip(PARAM_NAMES, flat.mean(0))), dict(zip(PARAM_NAMES, total))
    for name in ("alpha", "beta"):
        assert abs(mean[name] - CONFIG[name]) < 4 * std[name]


def test_straightening_removes_a_curved_degeneracy():
    rng = np.random.default_rng(0)
    c = rng.normal(size=2000)
    b = c**2 + 0.1 * rng.normal(size=2000)  # b follows a parabola in c
    a = b * c - b + 0.01 * rng.normal(size=2000)  # a follows a cubic surface in (b, c)
    x = jnp.asarray(np.stack([a, b, c, rng.normal(size=2000)], axis=1))
    straighten, unstraighten = fit_straightening(x, 3)
    u = jax.vmap(straighten)(x)
    np.testing.assert_allclose(jax.vmap(unstraighten)(u), x, atol=1e-10)
    np.testing.assert_allclose(jnp.linalg.det(jax.jacfwd(straighten)(x[0])), 1.0, rtol=1e-10)
    np.testing.assert_allclose(u.std(0), [0.01, 0.1, c.std(), x[:, 3].std()], rtol=0.1)


def test_sys_cov_matches_resampled_calibrations(result):
    # the jackknife against linear response: posterior covariance times the scatter of
    # grad log P(S) over resampled calibrations, which holds for this near-Gaussian posterior
    likelihood = result["posterior"].likelihood
    flat = np.asarray(result["samples"], np.float64).reshape(-1, len(PARAM_NAMES))
    x = jnp.asarray(flat.mean(0), result["samples"].dtype)
    logw = np.asarray(likelihood.import_weights(x), np.float64)
    w = np.exp(logw - logw.max())
    s = np.asarray(jax.jacfwd(likelihood.import_weights)(x), np.float64)
    counts = np.random.default_rng(0).multinomial(len(w), np.full(len(w), 1 / len(w)), 1000)
    grads = (counts * w) @ s / (counts @ w)[:, None]
    Sigma, N = np.cov(flat.T), likelihood.spec_z.shape[0]
    expected = N**2 * Sigma @ np.cov(grads.T) @ Sigma
    sigma = np.sqrt(np.diag(result["sys_cov"]))
    np.testing.assert_allclose(sigma, np.sqrt(np.diag(expected)), rtol=0.3)


@pytest.mark.parametrize("plot", ["corner_plot", "chains_plot", "hubble_diagram"])
def test_diagnostic_plots(result, plot):
    assert isinstance(getattr(spartan.diagnostics, plot)(result), Figure)


def test_corner_plot_marks_the_simulated_values(result):
    np.testing.assert_array_equal(result["truth"], TRUTH)
    blue = to_rgba("#4682b4")  # corner's colour for truths

    def marked(result):
        fig = spartan.diagnostics.corner_plot(result, show_sys_cov=False)
        diagonal = np.array(fig.axes).reshape(len(TRUTH), len(TRUTH)).diagonal()
        return [
            x
            for ax in diagonal
            for line in ax.lines
            if to_rgba(line.get_color()) == blue
            for x in line.get_xdata()[:1]
        ]

    np.testing.assert_array_equal(marked(result), TRUTH)
    assert marked({**result, "truth": None}) == []  # a run without the trial's config
    # a true value that the samples do not reach still falls inside its axis
    far = np.asarray(TRUTH) + 10.0
    fig = spartan.diagnostics.corner_plot({**result, "truth": far}, show_sys_cov=False)
    diagonal = np.array(fig.axes).reshape(len(TRUTH), len(TRUTH)).diagonal()
    assert all(ax.get_xlim()[0] < x < ax.get_xlim()[1] for ax, x in zip(diagonal, far))


def test_saved_result_redraws_the_plots(result, tmp_path):
    run = {k: v for k, v in result.items() if k != "calibration_selected_ids"}
    spartan.save_result(run, tmp_path / "result.npz")
    loaded = spartan.load_result(tmp_path / "result.npz")
    assert set(loaded) == set(run) - {"posterior"}
    assert loaded["param_names"] == PARAM_NAMES and loaded["sim_config"] == run["sim_config"]
    for key in ("samples", "logps", "accepts", "burnin_samples", "sys_cov", "truth"):
        np.testing.assert_array_equal(loaded[key], run[key])
    for plot in ("corner_plot", "chains_plot", "hubble_diagram"):
        fig, again = (getattr(spartan.diagnostics, plot)(r) for r in (run, loaded))
        for ax, ax_again in zip(fig.axes, again.axes, strict=True):
            assert ax.get_xlim() == ax_again.get_xlim() and ax.get_ylim() == ax_again.get_ylim()
            assert len(ax.lines) == len(ax_again.lines)

    # a run without the calibration uncertainty or the trial's config loads with None for both
    spartan.save_result({**run, "sys_cov": None, "truth": None}, tmp_path / "bare.npz")
    bare = spartan.load_result(tmp_path / "bare.npz")
    assert bare["sys_cov"] is None and bare["truth"] is None


def test_chains_plot_with_burnin(result):
    fig = spartan.diagnostics.chains_plot(result, show_burnin=True)
    steps = fig.axes[0].lines[0].get_xdata()
    assert steps[0] == -NUM_BURNIN and steps[-1] == NUM_SAMPLES - 1


def test_corner_plot_sys_cov_markers(result):
    D = len(result["param_names"])
    orange = to_rgba(spartan.diagnostics.COL["calibration"])

    def markers(**kwargs):
        fig = spartan.diagnostics.corner_plot({**result, **kwargs.pop("override", {})}, **kwargs)
        return [line for ax in fig.axes for line in ax.lines if to_rgba(line.get_color()) == orange]

    lines = markers()
    assert len(lines) == D * (D + 1) // 2  # one bar per parameter, one ellipse per pair
    assert markers(show_sys_cov=False) == []
    assert markers(override={"sys_cov": None}) == []  # a run without it

    # the bar in the first column spans +/- 1 sigma, as wide as the ellipse below it
    sigma = np.sqrt(result["sys_cov"][0, 0])
    bar, ellipse = lines[0].get_xdata(), lines[1].get_xdata()
    np.testing.assert_allclose(bar[1] - bar[0], 2 * sigma, rtol=1e-5)
    np.testing.assert_allclose([ellipse.min(), ellipse.max()], bar, atol=1e-3 * sigma)

    # markers must not move the axis limits that corner chose
    plain = spartan.diagnostics.corner_plot(result, show_sys_cov=False)
    marked = spartan.diagnostics.corner_plot(result)
    for a, b in zip(plain.axes, marked.axes):
        assert a.get_xlim() == b.get_xlim() and a.get_ylim() == b.get_ylim()
