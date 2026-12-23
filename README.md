# Spartan

Spartan handles selection function effects in Hierarchical Bayesian Inference 
for supernova cosmology, without much fluff.

## What Spartan does

A supernova survey preferentially keeps bright supernovae, so the sample that
passes selection is not a fair draw from the population. Fitting cosmology to
that sample as if it were complete biases the result.

Spartan corrects for this inside the likelihood. For $N$ selected supernovae
with data $D_i$ and model parameters $\Omega$ (cosmology and standardisation),
the posterior is

$$
P(\Omega \mid \lbrace D_i\rbrace, \mathbb{S}) \propto P(\Omega) \prod_{i=1}^{N} \frac{P(D_i \mid \Omega)}{P(\mathbb{S} \mid \Omega)} ,
$$

where $P(\mathbb{S} \mid \Omega)$ is the probability that a supernova drawn from
the universe described by $\Omega$ passes selection. It is also essentially the
integral of the likelihood, making it a normalization constant. Spartan
estimates that probability from **one** calibration simulation, re-weighted for
each $\Omega$, so the survey never has to be re-simulated during sampling.

![Spartan explainer figure](graphics/spartan_explainer.png)

*Toy illustration, made by `graphics/spartan_explainer.py`. Top row: supernovae
are simulated at fiducial parameters $\Omega^*$ and each one either passes
selection or does not. Bottom row: the selected supernovae are re-weighted to a
different $\Omega$, and the sum of those weights gives
$P(\mathbb{S} \mid \Omega)$ across parameter space.*

The steps are:

1. **Calibration simulation.** Simulate supernovae once at fiducial parameters
   $\Omega^*$, with a deliberately broad absolute magnitude distribution, and 
   pass them through the full selection: light curves, SALT fits and cuts. Keep 
   the true parameters of the supernovae that were selected.
2. **Selection probability.** For any $\Omega$, each selected calibration
   supernova $j$ gets an importance weight

   $$
   w_j(\Omega) = \frac{\mathcal{N}\left(m_j \mid \mu(z_j; \Omega) + M_0 - \alpha x_{1,j} + \beta c_j,\ \sigma_\mathrm{int}\right)}{\mathcal{N}\left(M_j \mid M_0,\ \sigma_\mathrm{proposal}\right)} ,
   $$

   the probability of its true apparent magnitude $m_j$ under $\Omega$ over
   the probability with which its absolute magnitude $M_j$ was proposed. The
   mean weight is $P(\mathbb{S} \mid \Omega)$ up to a constant.
3. **Supernova likelihood.** Each trial supernova has a SALT fit
   $(m_B, x_1, c)$ with a $3 \times 3$ covariance and a spectroscopic
   redshift. The model is the Tripp relation
   $m_B = \mu(z; \Omega) + M_0 - \alpha x_1 + \beta c$ with intrinsic scatter
   $\sigma_\mathrm{int}$ and a Gaussian population for the true $(x_1, c)$,
   which is marginalised analytically, so $P(D_i \mid \Omega)$ is a
   three-dimensional Gaussian.
4. **Sampling.** The posterior is sampled with Hamiltonian Monte Carlo
   ([blackjax](https://github.com/blackjax-devs/blackjax)). The chains start at
   the calibration simulation's parameters, and during a burn-in each chain
   tunes its step size and a dense mass matrix (blackjax's window adaptation),
   starting from the inverse Hessian of the log posterior there. In the first
   half of the burn-in the likelihood is divided by `anneal` (10), which
   widens the posterior so that the chains spread along the degeneracy
   between the cosmological parameters. That degeneracy is a thin, curved
   ridge in $\Omega_m$, $w_0$ and $w_a$, which no mass matrix fits, so quartic
   polynomials are fit to the spread-out chains, $\Omega_m$ against
   $(w_0, w_a)$ and $w_0$ against $w_a$, and the run goes on sampling the
   residuals from them, in which the ridge is straight (a shift of each
   parameter by a function of the others, so the density needs no Jacobian
   factor). The fit is first made halfway through the hot half and made
   again at its end, once the chains have reached the ends of the ridge. At
   the end of the burn-in the chains share one mass matrix, the
   inverse of the Hessian averaged over burn-in samples, and the step sizes
   are tuned again for it (to accept 90% of the steps). Everything is
   written in JAX.
5. **Calibration sample size.** The weights only work while enough calibration
   supernovae carry weight. Spartan reports their effective sample size at the
   best sample, and estimates how much the posterior mean moves because the
   calibration simulation is finite, with a jackknife: the calibration
   supernovae are split into 64 chunks, each chunk is left out in turn, the
   posterior samples are reweighted for the selection probability without it,
   and the scatter of the 64 posterior means is scaled up to that of a whole
   new calibration sample. Leaving one chunk out changes the posterior only
   slightly, which keeps the reweighting reliable. The estimate is good to
   some tens of percent.

### What is sampled and what is fixed

`run_spartan` currently samples five parameters with Gaussian priors:

| Parameter | Meaning | Prior mean | Prior width |
|---|---|---|---|
| `Omega_m` | matter density | 0.3 | 0.1 |
| `w0` | dark energy equation of state today | -1 | 0.3 |
| `wa` | evolution of the equation of state, $w(z) = w_0 + w_a z / (1 + z)$ | 0 | 0.5 |
| `alpha` | stretch coefficient of the Tripp relation | 0.17 | 1 |
| `beta` | colour coefficient of the Tripp relation | 3.12 | 1 |

*Sampled parameters. Prior mean and prior width are the mean and standard
deviation of the Gaussian prior, in the units of the parameter (all are
dimensionless).*

Held fixed: a flat universe with $H_0 = 73$ km/s/Mpc, $M_0$ from the
calibration simulation settings, $\sigma_\mathrm{int} = 0.1$ mag and the
$(x_1, c)$ population. These and the priors are set in
`src/spartan/runner.py`, `src/spartan/prior.py` and
`src/spartan/likelihood.py`.

## Install

Spartan is not on PyPI (the name `spartan` there is a different package), so
install it from this repository:

```bash
git clone https://github.com/ConnorStoneAstro/Spartan.git
```

```bash
cd Spartan
```

```bash
pip install -e .
```

Spartan needs Python 3.11 or newer. It is built on
[caskade](https://github.com/ConnorStoneAstro/caskade), which must be told to
use JAX. If PyTorch is installed caskade picks it by default and Spartan fails
with a `TypeError`, so set this before running:

```bash
export CASKADE_BACKEND=jax
```

## Inputs

Spartan reads the output of two
[spartan-lcl-simulations](https://github.com/mcclearyj/spartan-lcl-simulations)
runs: the calibration run, and the run holding the supernovae being analysed
(the trial sample). It needs three files from the first and one from the second,
and takes the second's config as an option.

| Argument | File in the run directory | What it holds | Columns or keys used |
|---|---|---|---|
| `calibration_lightcurves` | `simulated_lightcurves.parquet` | every simulated calibration supernova, selected or not, with its true parameters | `id`, `redshift`, `true_mu`, `true_M_abs`, `true_x1`, `true_c` |
| `calibration_fits` | `selected_lc_fits.parquet` | the calibration supernovae that passed selection | `id` |
| `calibration_sim_config` | `run_plan.yaml` or `run_summary.yaml` | the config the calibration simulation was run with | `M0`, `M_abs_scatter`, `alpha`, `beta`, under `config` → `population` |
| `trial_fits` | `selected_lc_fits.parquet` of the trial run | SALT fits of the selected supernovae to analyse | `redshift`, `fit_mB`, `fit_x0`, `fit_x1`, `fit_c`, `cov_x0_x0`, `cov_x0_x1`, `cov_x0_c`, `cov_x1_x1`, `cov_x1_c`, `cov_c_c` |
| `trial_sim_config` (optional) | `run_plan.yaml` of the trial run | the config the trial simulation was run with; only read to report the true values of the sampled parameters | `Om0`, `w0`, `wa` under `config` → `cosmology` → `params`; `alpha`, `beta` under `config` → `population` |

*Input files of `run_spartan`. Argument is the name of the function argument;
File is the name the simulation gives the file inside a run's output directory;
the last column lists the only columns (parquet) or keys (YAML) that Spartan
reads, so others may be present. `id` identifies a supernova within a run and
links the calibration fits to their true parameters. `true_mu` is the true
distance modulus and `true_M_abs` the true absolute magnitude, both in mag;
`M_abs_scatter` is the standard deviation of the proposal absolute magnitude
distribution in mag; the `cov_*` columns are the SALT fit covariance in
$(x_0, x_1, c)$, which Spartan converts to $(m_B, x_1, c)$.*

Files written by the earlier notebook version of the simulation
(`lightcurves_*.parquet`, `selected_fits_*.parquet`, `sim_config_*.npz`) are no
longer read.

## Running

```python
from pathlib import Path

import spartan

CALIBRATION = Path("/path/to/sims/calibration_run")
TRIAL = Path("/path/to/sims/trial_run")
result = spartan.run_spartan(
    CALIBRATION / "simulated_lightcurves.parquet",
    CALIBRATION / "selected_lc_fits.parquet",
    CALIBRATION / "run_plan.yaml",
    TRIAL / "selected_lc_fits.parquet",
    TRIAL / "run_plan.yaml",  # optional: the true values, for the corner plot
)
spartan.save_result(result, "result.npz")
```

Progress, the acceptance rates, the effective sample size and the calibration
uncertainty are printed along the way. `num_burnin` (default 500) and
`num_samples` (default 5,000) set the number of burn-in steps and of kept
samples per chain, `step_size` (the step size the tuning starts from) and
`num_integration_steps` (default 8) set the HMC trajectory, `anneal=1` turns
off the annealed first half of the burn-in, and `sys_error=False`
skips the calibration uncertainty.

`run_spartan` returns a dictionary:

| Key | Contents |
|---|---|
| `param_names` | names of the sampled parameters, in the order of the last axis of `samples` |
| `initial_params` | starting point of the chains, shape `(D,)` |
| `truth` | values the trial run was simulated with, shape `(D,)`, or `None` if its config was not given |
| `samples` | posterior samples, shape `(num_samples, num_chains, D)` |
| `logps` | log posterior of each sample, shape `(num_samples, num_chains)` |
| `accepts` | whether each step was accepted, shape `(num_samples, num_chains)` |
| `burnin_samples`, `burnin_logps`, `burnin_accepts` | the same three arrays for the burn-in steps, with `num_burnin` in place of `num_samples` |
| `step_size`, `inverse_mass_matrix` | the settings each chain sampled with, shapes `(num_chains,)` and `(num_chains, D, D)`; the mass matrix is the same for all |
| `ess_at_map` | effective number of calibration supernovae at the highest-posterior sample |
| `sys_cov` | `(D, D)` covariance of the posterior mean over draws of the calibration sample, from a jackknife over 64 chunks of it, or `None` if it was skipped |
| `posterior` | the caskade module that was sampled; `posterior.likelihood` and `posterior.prior` are its parts |
| `calibration` | the calibration table as a pandas DataFrame, with a boolean `selected` column added |
| `trial` | the trial fits table as a pandas DataFrame |
| `sim_config` | the config of the calibration simulation as a nested dictionary, one entry per section (`sim_config["population"]["M0"]`) |

*Contents of the dictionary returned by `run_spartan`. `D` is the number of
sampled parameters (five) and `num_chains` is four by default. `samples` holds
only the steps after the burn-in.*

`spartan.save_result(result, "result.npz")` writes everything but `posterior`
to one file, keeping of the two tables only the columns the plots below use.
`spartan.load_result("result.npz")` reads it back, so the plots can be redrawn
without fitting again.

## Diagnostic plots

`spartan.diagnostics` has plots that take the result dictionary and return a
matplotlib figure:

```python
import matplotlib.pyplot as plt

spartan.diagnostics.chains_plot(result)
spartan.diagnostics.corner_plot(result).savefig("corner_plot.png", dpi=300)
spartan.diagnostics.hubble_diagram(result)
plt.show()
```

- `chains_plot`: the trace of every sampled parameter and of the log posterior,
  one line per chain, with the acceptance rate. Use it to check that the chains
  agree with each other. `show_burnin=True` adds the burn-in steps, to check
  that the burn-in was long enough.
- `corner_plot`: the posterior of the sampled parameters, with blue lines at
  the values the trial run was simulated with (`truth`). The calibration
  systematic `sys_cov` is drawn in orange in the bottom left of each panel: a
  bar spanning ±1σ on the diagonal
  and the 1σ ellipse of each pair of parameters off it. Pass
  `show_sys_cov=False` to leave it out.
- `hubble_diagram`: the calibration supernovae that were and were not selected,
  and the trial supernovae, against redshift, with the mean residual from the
  calibration cosmology in redshift bins. It shows where selection sets in, and
  whether the selected calibration supernovae cover the trial sample.

## Development

```bash
pip install -e ".[dev]"
```

```bash
python -m pytest
```

The tests set the JAX backend themselves. They run on every pull request and on
pushes to `main`.
