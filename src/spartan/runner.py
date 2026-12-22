import json
from pathlib import Path
import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from spartan import SpartanLikelihood, Prior_specz_AB, hmc_sampler, hmc_window_adaptation, Cosmology
from spartan.func.precision import precise_logsumexp

# Columns of the two supernova tables that the diagnostic plots use
PLOT_COLUMNS = {
    "calibration": ["redshift", "true_mu", "true_M_abs", "selected"],
    "trial": ["redshift", "fit_mB", "fit_x1", "fit_c"],
}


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
    thinning: int = 50,
    bootstrap_sys_error: bool = True,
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
        starting point.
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
        1 skips this.
    thinning : int
        Only every ``thinning``-th sample is used in the bootstrap.
    bootstrap_sys_error : bool
        Whether to bootstrap the calibration sample to estimate the uncertainty
        from its finite size.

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
        (num_chains, D, D), the tuned settings each chain sampled with.
        ``ess_at_map``: effective number of calibration supernovae at the
        highest posterior sample.
        ``sys_cov``: (D, D) covariance of the posterior mean under bootstrap of
        the calibration sample, or None if ``bootstrap_sys_error`` is False.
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

    def curvature_covariance(x):
        """Covariance of the Gaussian with the curvature the log posterior has at x."""
        w, V = jnp.linalg.eigh(-jax.hessian(posterior.log_posterior)(x))
        # The floor caps every direction at 30 widths of the stiffest parameter, far short of
        # the Omega_m-w0-wa degeneracy, whose curvature is near zero and changes sign along
        # it: only a starting point for the burn-in, which learns the mass matrix from samples.
        w = jnp.maximum(jnp.abs(w), 1e-3 * w.max())  # flip negatives, floor tiny ones
        cov = (V / w) @ V.T  # inverse of the repaired -H
        return 0.5 * (cov + cov.T)  # clean up asymmetry from round-off

    def burn_in(key, chains, num, inverse_mass_matrix):
        out = hmc_window_adaptation(
            key,
            chains,
            posterior.log_posterior,
            num,
            step_size,
            inverse_mass_matrix,
            num_integration_steps,
        )
        print(f"acceptance rate {out[2].mean():.3f}, tuned step sizes {out[3]}")
        return out

    key_hot, key_burnin, key, key_bootstrap = jax.random.split(jax.random.key(0), 4)
    D = params.shape[0]
    chains = jnp.repeat(params[None, :], num_chains, axis=0)
    num_hot = num_burnin // 2 if anneal > 1 else 0

    # Burn in, tuning step size and mass matrix from the curvature at the starting point
    burnin = []
    if num_hot:
        print(f"Burning in with the likelihood divided by {anneal}...")
        posterior.temperature = anneal
        hot = burn_in(key_hot, chains, num_hot, curvature_covariance(params))
        posterior.temperature = 1.0
        # full log posterior of the hot chains, for the record; in batches to bound memory
        full = jax.lax.map(posterior.log_posterior, hot[0].reshape(-1, D), batch_size=16)
        burnin.append((hot[0], full.reshape(num_hot, num_chains), hot[2]))
        # continue from where the hot chains got to; the widths the data set shrink back
        chains, inverse_mass_matrix = hot[0][-1], hot[4] / anneal
    else:
        inverse_mass_matrix = curvature_covariance(params)
    print("Burning in...")
    cold = burn_in(key_burnin, chains, num_burnin - num_hot, inverse_mass_matrix)
    burnin.append(cold[:3])
    burnin_samples, burnin_logps, burnin_accepts = (jnp.concatenate(a) for a in zip(*burnin))
    step_sizes, inverse_mass_matrix = cold[3], cold[4]
    burnin_logps = np.asarray(burnin_logps, np.float64) + logp_offset  # full values, 64-bit

    # Draw samples, continuing the chains with their tuned settings
    print("Drawing samples...")
    logp_offset = set_offset(burnin_samples.reshape(-1, D)[np.argmax(burnin_logps)])
    samples, logps, accepts = hmc_sampler(
        key,
        burnin_samples[-1],
        posterior.log_posterior,
        num_samples,
        step_sizes,
        inverse_mass_matrix,
        num_integration_steps,
    )
    logps = np.asarray(logps, np.float64) + logp_offset
    likelihood.offset = 0.0

    # Report results
    print("Acceptance rate:", accepts.mean())
    print("samples shape:", samples.shape)
    print("logps shape:", logps.shape)

    # Effective sample size
    ess_at_map = likelihood.ESS(samples.reshape(-1, samples.shape[2])[np.argmax(logps)])
    print("ESS at MAP: ", ess_at_map)

    # Bootstrap systematic error estimate
    sys_cov = None
    if bootstrap_sys_error:
        thinned_samples = samples[::thinning, :, :].reshape(
            -1, samples.shape[2]
        )  # thin by a factor of 50 for bootstrap
        # in batches: all thinned samples at once need tens of GB for 10^5 supernovae
        logw = jax.lax.map(likelihood.import_weights, thinned_samples, batch_size=16)

        K = likelihood.spec_z.shape[0]  # number of thinned samples
        J = logw.shape[1]  # number of fiducial samples

        # logsumexp in two parts, since its small changes are multiplied by K below
        q_all, r_all = jax.vmap(precise_logsumexp)(logw)

        def boot_mean(key):
            idx = jax.random.choice(key, J, (J,))
            q, r = jax.vmap(precise_logsumexp)(logw[:, idx])
            dlogP = (q - q_all) + (r - r_all)
            p = jax.nn.softmax(-K * dlogP)  # reweight posterior samples
            return p @ thinned_samples

        means = jax.lax.map(boot_mean, jax.random.split(key_bootstrap, 128), batch_size=4)
        sys_cov = jnp.cov(means.T)
        print("systematic uncertainty:", jnp.sqrt(jnp.diag(sys_cov)))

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
