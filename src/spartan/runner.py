import itertools
import json
from pathlib import Path
import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from spartan import (
    SpartanLikelihood,
    Prior_specz_AB,
    hmc_sampler,
    hmc_step_size_adaptation,
    hmc_window_adaptation,
    Cosmology,
)

# Columns of the two supernova tables that the diagnostic plots use
PLOT_COLUMNS = {
    "calibration": ["redshift", "true_mu", "true_M_abs", "selected"],
    "trial": ["redshift", "fit_mB", "fit_x1", "fit_c"],
}


def fit_straightening(samples, num, degree=4):
    """
    A change of variables that straightens a curved degeneracy between the first ``num``
    parameters: each of them but the last has a polynomial of the later ones subtracted,
    fit by least squares to ``samples`` (S, D), so what is left of it no longer follows them.

    Returns ``straighten`` and ``unstraighten``, each (D,) -> (D,) and the inverse of the
    other. A density needs no Jacobian factor under them: each parameter is only shifted by
    a function of later ones, so volumes are unchanged.
    """
    samples = np.asarray(samples, np.float64)
    center, scale = samples.mean(0), samples.std(0)
    fits = []  # for each parameter, the powers (terms, later parameters) and coefficients
    for i in range(num - 1):
        exponents = itertools.product(range(degree + 1), repeat=num - 1 - i)
        powers = [e for e in exponents if sum(e) <= degree]
        z = (samples[:, i + 1 : num] - center[i + 1 : num]) / scale[i + 1 : num]
        design = np.prod(z[:, None, :] ** np.array(powers), axis=2)
        fits.append((np.array(powers), np.linalg.lstsq(design, samples[:, i])[0]))

    def curve(i, x):
        powers, coefficients = fits[i]
        z = (x[i + 1 : num] - jnp.asarray(center[i + 1 : num], x.dtype)) / jnp.asarray(
            scale[i + 1 : num], x.dtype
        )
        return jnp.prod(z**powers, axis=1) @ jnp.asarray(coefficients, x.dtype)

    def straighten(x):
        return x.at[: num - 1].add(-jnp.stack([curve(i, x) for i in range(num - 1)]))

    def unstraighten(u):
        for i in reversed(range(num - 1)):  # the later parameters first, each curve needs them
            u = u.at[i].add(curve(i, u))
        return u

    return straighten, unstraighten


def save_result(result, path):
    """
    Write the dictionary returned by ``run_spartan`` to one ``.npz`` file, for
    ``load_result``. Everything the diagnostic plots use is kept: all arrays, the
    simulation config, and of the two supernova tables the columns that are plotted.
    The posterior object is not saved.
    """
    skip = ("posterior", "sim_config", *PLOT_COLUMNS)
    arrays = {k: np.asarray(v) for k, v in result.items() if k not in skip and v is not None}
    arrays["sim_config"] = json.dumps(result["sim_config"])
    for table, columns in PLOT_COLUMNS.items():
        arrays.update({f"{table}.{column}": result[table][column].to_numpy() for column in columns})
    np.savez(path, **arrays)


def load_result(path):
    """A result written by ``save_result``, ready for the diagnostic plots."""
    arrays = dict(np.load(path))
    tables = {
        table: pd.DataFrame({column: arrays.pop(f"{table}.{column}") for column in columns})
        for table, columns in PLOT_COLUMNS.items()
    }
    return {
        "sys_cov": None,  # absent from the file when the run had none
        "truth": None,
        **arrays,
        **tables,
        "param_names": [str(name) for name in arrays["param_names"]],
        "sim_config": json.loads(str(arrays["sim_config"])),
    }


def run_spartan(
    calibration_lightcurves: Path,
    calibration_fits: Path,
    calibration_sim_config: Path,
    trial_fits: Path,
    trial_sim_config: Path = None,
    num_samples: int = 5000,
    num_burnin: int = 500,
    num_chains: int = 4,
    step_size: float = 0.5,
    num_integration_steps: int = 8,
    anneal: float = 10.0,
    sys_error: bool = True,
):
    """
    Fit cosmology and standardisation parameters to the trial supernovae, using
    the calibration simulation to account for selection.

    The inputs are the files of two ``spartan-lcl-simulations`` runs: the
    calibration run and the run to be analysed.

    Parameters
    ----------
    calibration_lightcurves : Path
        Parquet table of every simulated supernova in the calibration run, with
        its true parameters (``simulated_lightcurves.parquet``).
    calibration_fits : Path
        Parquet table of the calibration supernovae that passed selection, with
        their ``id`` in ``calibration_lightcurves`` (``selected_lc_fits.parquet``).
    calibration_sim_config : Path
        YAML file holding the config the calibration simulation was run with
        (``run_plan.yaml`` or ``run_summary.yaml``).
    trial_fits : Path
        Parquet table of SALT fits for the selected supernovae to be analysed
        (``selected_lc_fits.parquet`` of the trial run).
    trial_sim_config : Path, optional
        YAML file holding the config the trial simulation was run with
        (``run_plan.yaml`` of the trial run). Only used to report the true values
        of the sampled parameters, which the corner plot then marks.
    num_samples : int
        Number of HMC samples per chain kept after the burn-in.
    num_burnin : int
        Number of HMC steps per chain run before sampling and returned
        separately, during which each chain tunes its step size and mass matrix
        (window adaptation), starting from the curvature of the posterior at the
        starting point. The chains then share one mass matrix, the inverse of
        the mean curvature of the posterior over burn-in samples, and the last
        fifth of the cold burn-in tunes the step sizes for it.
    num_chains : int
        Number of HMC chains to run in parallel.
    step_size : float
        Leapfrog step size the burn-in starts from, in units where the posterior
        has unit width.
    num_integration_steps : int
        Leapfrog steps per HMC sample.
    anneal : float
        The first half of the burn-in samples the posterior with the likelihood
        divided by ``anneal``, which widens it by ``sqrt(anneal)`` where the data
        dominate, so the chains spread along degeneracies before they settle.
        Halfway through it the curved degeneracy between Omega_m, w0 and wa is
        fit with polynomials to these chains, and from there on the run samples
        variables in which it is straight (``fit_straightening``); the fit is
        made again at the end of the hot half, from chains that by then have
        reached the ends of the degeneracy. 1 skips all of this.
    sys_error : bool
        Whether to estimate how much the posterior mean moves because the
        calibration sample is finite (``sys_cov``).

    Returns
    -------
    dict
        ``param_names``: names of the D sampled parameters, in column order.
        ``initial_params``: (D,) starting point of the chains.
        ``truth``: (D,) values the trial run was simulated with, or None
        without ``trial_sim_config``.
        ``samples``: (num_samples, num_chains, D) posterior samples.
        ``logps``: (num_samples, num_chains) log posterior of each sample
        (64-bit numpy array).
        ``accepts``: (num_samples, num_chains) whether each step was accepted.
        ``burnin_samples``, ``burnin_logps``, ``burnin_accepts``: the same
        for the num_burnin steps before them.
        ``step_size``, ``inverse_mass_matrix``: (num_chains,) and
        (num_chains, D, D), the tuned settings each chain sampled with (the
        mass matrix is the same for every chain, and is that of the straightened
        variables).
        ``ess_at_map``: effective number of calibration supernovae at the
        highest posterior sample.
        ``sys_cov``: (D, D) covariance of the posterior mean over draws of the
        calibration sample, from a jackknife over 64 chunks of it (good to
        some tens of percent), or None if ``sys_error`` is False.
        ``posterior``: the caskade module that was sampled.
        ``calibration``: the calibration table, with a boolean ``selected`` column.
        ``trial``: the trial fits table.
        ``sim_config``: the config of the calibration simulation, by section.
    """

    # Load data
    print("Loading data...")
    cal_lc_table = pq.read_table(calibration_lightcurves).to_pandas()
    cal_fits_table = pq.read_table(calibration_fits).to_pandas()
    with open(calibration_sim_config) as f:
        cal_sim_config = yaml.safe_load(f)["config"]
    population = cal_sim_config["population"]
    trial_fits_table = pq.read_table(trial_fits).to_pandas()

    # Make cosmology
    cosmo = Cosmology(H0=73.0, Omega_m=0.3, w0=-1.0, wa=0.0)
    cosmo.Omega_m.to_dynamic()
    cosmo.w0.to_dynamic()
    cosmo.wa.to_dynamic()

    # Build likelihood
    print("Building likelihood...")
    cal_selected_truth = cal_lc_table.set_index("id").loc[cal_fits_table["id"]]
    cov = jnp.array(
        trial_fits_table[
            [
                "cov_x0_x0",
                "cov_x0_x1",
                "cov_x0_c",
                "cov_x0_x1",
                "cov_x1_x1",
                "cov_x1_c",
                "cov_x0_c",
                "cov_x1_c",
                "cov_c_c",
            ]
        ]
        .to_numpy()
        .reshape(-1, 3, 3)
    )
    N = cov.shape[0]
    # convert x0 variance to magnitude variance
    J = jax.vmap(jnp.diag)(
        jnp.stack(
            [
                jnp.array(-2.5 / (trial_fits_table["fit_x0"].to_numpy() * np.log(10))),
                jnp.ones(N),
                jnp.ones(N),
            ],
            axis=1,
        )
    )
    cov = jnp.einsum("nij,njk->nik", J, jnp.einsum("nij,njk->nik", cov, J.transpose(0, 2, 1)))
    likelihood = SpartanLikelihood(
        cosmology=cosmo,
        spec_z=jnp.array(trial_fits_table["redshift"].to_numpy()),
        salt_fit=jnp.array(trial_fits_table[["fit_mB", "fit_x1", "fit_c"]].to_numpy()),
        salt_cov=cov,
        M0=population["M0"],
        model_M_std=0.1,
        fiducial_M_scat=population["M_abs_scatter"],
        fiducial_M_abs=jnp.array(cal_selected_truth["true_M_abs"].to_numpy()),
        fiducial_z=jnp.array(cal_selected_truth["redshift"].to_numpy()),
        fiducial_mu=jnp.array(cal_selected_truth["true_mu"].to_numpy()),
        fiducial_x1=jnp.array(cal_selected_truth["true_x1"].to_numpy()),
        fiducial_c=jnp.array(cal_selected_truth["true_c"].to_numpy()),
        fiducial_alpha=population["alpha"],
        fiducial_beta=population["beta"],
    )
    likelihood.alpha.to_dynamic()
    likelihood.beta.to_dynamic()

    # Make prior
    prior = Prior_specz_AB(
        cosmology=likelihood.cosmology,
        alpha=likelihood.alpha,
        beta=likelihood.beta,
        M0=likelihood.M0,
        Mstd=likelihood.Mstd,
    )

    # Make posterior
    print("Building posterior...")

    class Posterior(ck.Module):
        def __init__(self, likelihood: SpartanLikelihood, prior: Prior_specz_AB):
            super().__init__()
            self.likelihood = likelihood
            self.prior = prior

        @ck.forward
        def log_posterior(self):
            return self.likelihood.log_likelihood() / self.temperature + self.prior.log_prior()

    posterior = Posterior(likelihood, prior)
    posterior.temperature = 1.0  # what the likelihood is divided by (annealing)
    print(posterior)
    params = posterior.get_values()

    def set_offset(x):
        """
        Make log posteriors relative to the one at x, and return that one. A 32-bit float
        holds the full value (-2.5e5 for 2e5 supernovae) to 0.016 only, and a value near
        zero far better, so each sampling stage works relative to a point close to it.
        """
        likelihood.offset = 0.0
        likelihood.offset = posterior.log_posterior(x)
        return np.float64(likelihood.offset)

    logp_offset = set_offset(params)
    print("log posterior: ", logp_offset)

    def curvature_covariance(log_prob, xs, scale):
        """
        Covariance of the Gaussian with the mean curvature log_prob has over the points
        xs, worked out in coordinates z with x = point + scale @ z: 32-bit floats
        cannot invert the curvature in parameter units, where alpha is 1e3 times narrower
        than wa.
        """

        def hessian(x):
            return jax.hessian(lambda z: log_prob(x + scale @ z))(jnp.zeros_like(x))

        # one point at a time to bound memory
        w, V = jnp.linalg.eigh(-jax.lax.map(hessian, xs, batch_size=1).mean(0))
        # At one point the curvature along the Omega_m-w0-wa degeneracy is near zero and
        # changes sign; the floor caps that direction at 30 widths of the stiffest one.
        w = jnp.maximum(jnp.abs(w), 1e-3 * w.max())  # flip negatives, floor tiny ones
        cov = scale @ (V / w) @ V.T @ scale.T  # inverse of the repaired -H
        return 0.5 * (cov + cov.T)  # clean up asymmetry from round-off

    def burn_in(key, log_prob, chains, num, inverse_mass_matrix):
        out = hmc_window_adaptation(
            key,
            chains,
            log_prob,
            num,
            step_size,
            inverse_mass_matrix,
            num_integration_steps,
        )
        print(f"acceptance rate {out[2].mean():.3f}, tuned step sizes {out[3]}")
        return out

    key_hot, key_explore, key_burnin, key, key_tune = jax.random.split(jax.random.key(0), 5)
    D = params.shape[0]
    chains = jnp.repeat(params[None, :], num_chains, axis=0)
    num_hot = num_burnin // 2 if anneal > 1 else 0

    # Burn in, tuning step size and mass matrix from the curvature at the starting point
    burnin = []
    straighten = unstraighten = lambda x: x
    start = curvature_covariance(posterior.log_posterior, params[None], jnp.eye(D))
    if num_hot:
        print(f"Burning in with the likelihood divided by {anneal}...")
        posterior.temperature = anneal
        spread = burn_in(key_hot, posterior.log_posterior, chains, num_hot // 2, start)
        # The posterior is a thin curved ridge in Omega_m, w0 and wa, which no mass matrix
        # fits. The hot chains have started to spread along it, so the second half of them
        # shows its shape, and from here on variables in which it is straight are sampled.
        # ponytail: takes the cosmological parameters to be the first three, as caskade lists them
        settled = spread[0][num_hot // 4 :].reshape(-1, D)
        straighten, unstraighten = fit_straightening(settled, 3)
        # In those variables the hot chains reach the ends of the ridge, where the first fit
        # was extrapolating, so the fit is made again from them.
        explore = burn_in(
            key_explore,
            lambda u: posterior.log_posterior(unstraighten(u)),
            jax.vmap(straighten)(spread[0][-1]),
            num_hot - num_hot // 2,
            jnp.cov(jax.vmap(straighten)(settled).T),
        )
        posterior.temperature = 1.0
        explored = jax.vmap(jax.vmap(unstraighten))(explore[0])
        straighten, unstraighten = fit_straightening(explored.reshape(-1, D), 3)
        # full log posterior of the hot chains, for the record; in batches to bound memory
        hot = jnp.concatenate([spread[0], explored])
        full = jax.lax.map(posterior.log_posterior, hot.reshape(-1, D), batch_size=16)
        accepts = jnp.concatenate([spread[2], explore[2]])
        burnin.append((hot, full.reshape(num_hot, num_chains), accepts))
        # continue from where the hot chains got to; the widths the data set shrink back
        chains = jax.vmap(straighten)(explored[-1])
        start = jnp.cov(jax.vmap(straighten)(explored.reshape(-1, D)).T) / anneal
    log_prob = lambda u: posterior.log_posterior(unstraighten(u))
    to_parameters = jax.vmap(jax.vmap(unstraighten))
    print("Burning in...")
    num_tune = (num_burnin - num_hot) // 5
    cold = burn_in(key_burnin, log_prob, chains, num_burnin - num_hot - num_tune, start)
    burnin.append((to_parameters(cold[0]), *cold[1:3]))
    # What is left of the curvature still turns the narrow direction a little along the
    # ridge, and a covariance of samples is as wide as the whole ridge in directions where
    # it is locally thin, which makes leapfrog steps unstable there. The mean curvature
    # weights each direction by how stiff it gets, so one mass matrix for all chains comes
    # from it, at 8 points per chain of the second half of this burn-in.
    picks = cold[0][np.linspace(len(cold[0]) // 2, len(cold[0]) - 1, 8).astype(int)]
    inverse_mass_matrix = curvature_covariance(
        log_prob, picks.reshape(-1, D), jnp.linalg.cholesky(cold[4].mean(0))
    )
    # The last fifth of the burn-in tunes the step sizes that go with it.
    tune = hmc_step_size_adaptation(
        key_tune,
        cold[0][-1],
        log_prob,
        num_tune,
        step_size,
        inverse_mass_matrix,
        num_integration_steps,
    )
    print(f"mean-curvature mass matrix: acceptance rate {tune[2].mean():.3f}, step sizes {tune[3]}")
    inverse_mass_matrix = jnp.broadcast_to(inverse_mass_matrix, cold[4].shape)
    burnin.append((to_parameters(tune[0]), *tune[1:3]))
    burnin_samples, burnin_logps, burnin_accepts = (jnp.concatenate(a) for a in zip(*burnin))
    step_sizes = tune[3]
    burnin_logps = np.asarray(burnin_logps, np.float64) + logp_offset  # full values, 64-bit

    # Draw samples, continuing the chains with their tuned settings
    print("Drawing samples...")
    logp_offset = set_offset(burnin_samples.reshape(-1, D)[np.argmax(burnin_logps)])
    samples, logps, accepts = hmc_sampler(
        key,
        tune[0][-1],
        log_prob,
        num_samples,
        step_sizes,
        inverse_mass_matrix,
        num_integration_steps,
    )
    samples = to_parameters(samples)
    logps = np.asarray(logps, np.float64) + logp_offset
    likelihood.offset = 0.0

    # Report results
    print("Acceptance rate:", accepts.mean())
    print("samples shape:", samples.shape)
    print("logps shape:", logps.shape)

    # Effective sample size
    ess_at_map = likelihood.ESS(samples.reshape(-1, samples.shape[2])[np.argmax(logps)])
    print("ESS at MAP: ", ess_at_map)

    # Calibration systematic: how far the posterior mean would move with another draw of the
    # calibration supernovae, by a jackknife. The calibration is split into 64 chunks; leaving
    # one out changes log P(S) a little at every posterior sample, the samples are reweighted
    # for that change and their mean taken. The 64 means scatter 63 times less than means
    # from one chunk each would, which the jackknife factor (K - 1) / K * sum undoes; leaving
    # out keeps the reweighting gentle, where one chunk alone moves the posterior too far.
    sys_cov = None
    if sys_error:
        K = 64
        flat = np.asarray(samples, np.float64).reshape(-1, D)
        theta = flat[:: max(1, len(flat) // 1000)]  # thinned, the chains are correlated
        logw = jax.jit(likelihood.import_weights)
        share = []  # (len(theta), K) fraction of the weight total that each chunk holds
        for x in theta:
            w = np.asarray(logw(jnp.asarray(x, samples.dtype)), np.float64)
            # ponytail: every K-th supernova is a chunk, the last few (fewer than K) unused
            w = np.exp(w - w.max())[: len(w) // K * K].reshape(-1, K).sum(0)
            share.append(w / w.sum())
        N = likelihood.spec_z.shape[0]
        change = -N * np.log1p(-np.array(share))  # to the log posterior, without each chunk
        reweight = np.exp(change - change.max(0))
        means = (reweight / reweight.sum(0)).T @ theta  # (K, D)
        deviation = means - means.mean(0)
        sys_cov = (K - 1) / K * deviation.T @ deviation
        print("systematic uncertainty:", np.sqrt(np.diag(sys_cov)))

    param_names = [param.name for param in posterior.dynamic_params]
    truth = None
    if trial_sim_config is not None:
        with open(trial_sim_config) as f:
            trial_config = yaml.safe_load(f)["config"]
        cosmology = trial_config["cosmology"]["params"]
        simulated = {  # a cosmology class without w0 or wa has the LambdaCDM values
            "Omega_m": cosmology["Om0"],
            "w0": cosmology.get("w0", -1.0),
            "wa": cosmology.get("wa", 0.0),
            **trial_config["population"],
        }
        truth = np.array([simulated[name] for name in param_names])

    cal_lc_table["selected"] = cal_lc_table["id"].isin(cal_fits_table["id"])
    return {
        "param_names": param_names,
        "initial_params": params,
        "truth": truth,
        "samples": samples,
        "logps": logps,
        "accepts": accepts,
        "burnin_samples": burnin_samples,
        "burnin_logps": burnin_logps,
        "burnin_accepts": burnin_accepts,
        "step_size": step_sizes,
        "inverse_mass_matrix": inverse_mass_matrix,
        "ess_at_map": ess_at_map,
        "sys_cov": sys_cov,
        "posterior": posterior,
        "calibration": cal_lc_table,
        "trial": trial_fits_table,
        "sim_config": cal_sim_config,
    }
