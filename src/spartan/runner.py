from pathlib import Path
import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq
from corner import corner
import matplotlib.pyplot as plt

from spartan import SpartanLikelihood, Prior_specz_AB, mala_sampler, Cosmology

COL = {
    "selected": "tab:green",
    "not_selected": "tab:red",
    "calibration": "tab:orange",
    "trial": "tab:purple",
    "proposal": "tab:blue",
}


def run_spartan(
    calibration_lightcurves: Path,
    calibration_fits: Path,
    calibration_sim_config: Path,
    trial_fits: Path,
    saveto: Path = Path("."),
    num_samples: int = 5000,
    bootstrap_sys_error: bool = True,
):

    # Load data
    print("Loading data...")
    cal_lc_table = pq.read_table(calibration_lightcurves).to_pandas()
    cal_fits_table = pq.read_table(calibration_fits).to_pandas()
    cal_sim_config = {k: v.item() for k, v in np.load(calibration_sim_config).items()}
    trial_fits_table = pq.read_table(trial_fits).to_pandas()

    # Make cosmology
    cosmo = Cosmology(H0=73.0, Omega_m=0.3, w0=-1.0, wa=0.0)
    cosmo.Omega_m.to_dynamic()
    cosmo.w0.to_dynamic()
    cosmo.wa.to_dynamic()

    # Build likelihood
    print("Building likelihood...")
    cal_selected_truth = cal_lc_table.set_index("id").loc[cal_fits_table.index]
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
        M0=cal_sim_config["M0"],
        model_M_std=0.1,
        fiducial_M_scat=cal_sim_config["M_abs_scatter"],
        fiducial_M_abs=jnp.array(cal_selected_truth["true_M_abs"].to_numpy()),
        fiducial_z=jnp.array(cal_selected_truth["z"].to_numpy()),
        fiducial_mu=jnp.array(cal_selected_truth["true_mu"].to_numpy()),
        fiducial_x1=jnp.array(cal_selected_truth["true_x1"].to_numpy()),
        fiducial_c=jnp.array(cal_selected_truth["true_c"].to_numpy()),
        fiducial_alpha=cal_sim_config["alpha"],
        fiducial_beta=cal_sim_config["beta"],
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
            return self.likelihood.log_likelihood() + self.prior.log_prior()

    posterior = Posterior(likelihood, prior)
    print(posterior)
    print("log posterior: ", posterior.log_posterior())
    params = posterior.get_values()
    H = jax.hessian(posterior.log_posterior)(params)

    # Draw samples
    print("Drawing samples...")
    epsilon = 0.2
    w, V = jnp.linalg.eigh(-H)
    w = jnp.maximum(jnp.abs(w), 1e-3 * w.max())  # flip negatives, floor tiny ones
    mass_matrix = (V / w) @ V.T  # inverse of the repaired -H
    mass_matrix = 0.5 * (mass_matrix + mass_matrix.T)  # clean up asymmetry from round-off
    # mass_matrix = np.linalg.inv(-H)  # Use the inverse Hessian as the mass matrix for MALA
    key = jax.random.key(0)
    samples, logps, accepts = mala_sampler(
        key,
        initial_state=jnp.repeat(params[None, :], 4, axis=0),
        log_prob=posterior.log_posterior,
        num_samples=num_samples,
        epsilon=epsilon,
        mass_matrix=mass_matrix,
    )

    # Report results
    print("Acceptance rate:", accepts.mean())
    print("samples shape:", samples.shape)
    print("logps shape:", logps.shape)

    # Effective sample size
    print(
        "ESS at MAP: ",
        likelihood.ESS(samples.reshape(-1, samples.shape[2])[jnp.argmax(logps.reshape(-1))]),
    )

    # Bootstrap systematic error estimate
    if bootstrap_sys_error:
        thinned_samples = samples[::50, :, :].reshape(
            -1, samples.shape[2]
        )  # thin by a factor of 50 for bootstrap
        logw = jax.vmap(likelihood.import_weights)(thinned_samples)

        K = likelihood.spec_z.shape[0]  # number of thinned samples
        J = logw.shape[1]  # number of fiducial samples

        def boot_mean(key):
            idx = jax.random.choice(key, J, (J,))
            dlogP = jax.scipy.special.logsumexp(logw[:, idx], axis=1) - jax.scipy.special.logsumexp(
                logw, axis=1
            )
            p = jax.nn.softmax(-K * dlogP)  # reweight posterior samples
            return p @ thinned_samples

        means = jax.lax.map(boot_mean, jax.random.split(key, 128), batch_size=4)
        sys_cov = jnp.cov(means.T)
        print("systematic uncertainty:", jnp.sqrt(jnp.diag(sys_cov)))

    # Plot posterior
    figure = corner(
        np.array(samples.reshape(-1, samples.shape[2])),
        labels=[param.name for param in posterior.dynamic_params],
        truths=np.array(params),
    )
    plt.savefig(saveto / "corner_plot.png", dpi=300)
    plt.show()
