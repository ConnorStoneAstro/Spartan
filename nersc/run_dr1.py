"""Run Spartan on two spartan-lcl-simulations runs and report the memory it needed.

Writes result.npz (everything the diagnostic plots use, see spartan.save_result) and the
plots to the output directory. Meant for one GPU on Perlmutter; see run_interactive.sh.

To redraw the plots of a finished run from its result.npz, without fitting again:

    python run_dr1.py --out <output directory> --replot
"""

import argparse
import os
import resource
import time
from pathlib import Path

os.environ.setdefault("CASKADE_BACKEND", "jax")  # must be set before caskade is imported

import jax  # noqa: E402
import numpy as np  # noqa: E402

SIMS = Path(
    "/global/cfs/cdirs/lsst/groups/TD/SN/users/jemccl/spartan-lcl-simulations/sims/test_sims"
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--calibration", type=Path, default=SIMS / "dr1_lcdm_full")
parser.add_argument("--trial", type=Path, default=SIMS / "dr1_w0wa2")
parser.add_argument("--out", type=Path, required=True, help="output directory")
parser.add_argument("--num-samples", type=int, default=8000, help="samples kept per chain")
parser.add_argument("--num-burnin", type=int, default=2000, help="burn-in steps per chain")
parser.add_argument(
    "--anneal", type=float, default=10.0, help="likelihood divisor, 1st burn-in half"
)
parser.add_argument("--leapfrog-steps", type=int, default=8, help="leapfrog steps per sample")
parser.add_argument("--no-sys-error", action="store_true", help="skip the calibration uncertainty")
parser.add_argument("--no-plots", action="store_true")
parser.add_argument("--replot", action="store_true", help="redraw from result.npz in --out")
parser.add_argument("--x64", action="store_true", help="64-bit floats (JAX defaults to 32-bit)")
args = parser.parse_args()

if args.x64:
    jax.config.update("jax_enable_x64", True)

import spartan  # noqa: E402  (after the backend and the precision are chosen)


def memory_gb():
    """Peak memory so far: host (resident) and, on a GPU, device."""
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    stats = jax.devices()[0].memory_stats() or {}
    gpu = {
        k: round(stats[k] / 2**30, 2) for k in ("peak_bytes_in_use", "bytes_limit") if k in stats
    }
    return {"host_peak": round(host, 2), **gpu}


args.out.mkdir(parents=True, exist_ok=True)
print("device:", jax.devices()[0], "| x64:", args.x64, "| spartan", spartan.__version__)

if args.replot:
    result = spartan.load_result(args.out / "result.npz")
else:
    start = time.time()
    result = spartan.run_spartan(
        args.calibration / "simulated_lightcurves.parquet",
        args.calibration / "selected_lc_fits.parquet",
        args.calibration / "run_plan.yaml",
        args.trial / "selected_lc_fits.parquet",
        args.trial / "run_plan.yaml",
        num_samples=args.num_samples,
        num_burnin=args.num_burnin,
        anneal=args.anneal,
        num_integration_steps=args.leapfrog_steps,
        sys_error=not args.no_sys_error,
    )
    print(f"run_spartan took {time.time() - start:.0f} s | memory (GB): {memory_gb()}")
    spartan.save_result(result, args.out / "result.npz")

# Summary against the cosmology and standardisation the trial run was simulated with.
names, truth = result["param_names"], result["truth"]
samples = np.asarray(result["samples"])
kept = samples.reshape(-1, len(names))
# Chain mixing: spread of the chain means over the pooled spread (0 if the chains agree).
mixing = samples.mean(0).std(0) / kept.std(0)
sys = None if result["sys_cov"] is None else np.sqrt(np.diag(np.asarray(result["sys_cov"])))
print(f"{len(result['trial'])} trial, {int(result['calibration']['selected'].sum())} selected")
print(
    f"{'parameter':>10} {'truth':>8} {'mean':>9} {'std':>9} {'mixing':>7} {'calibration std':>16}"
)
for i, name in enumerate(names):
    print(
        f"{name:>10} {truth[i]:8.3f} {kept[:, i].mean():9.4f} {kept[:, i].std():9.4f} "
        f"{mixing[i]:7.2f} "
        f"{'' if sys is None else format(sys[i], '16.4f')}"
    )

if not args.no_plots:
    plots = {
        "chains_plot": spartan.diagnostics.chains_plot(result, show_burnin=True),
        "corner_plot": spartan.diagnostics.corner_plot(result),
        "hubble_diagram": spartan.diagnostics.hubble_diagram(result),
    }
    for name, figure in plots.items():
        figure.savefig(args.out / f"{name}.png", dpi=150)
print("memory (GB):", memory_gb())
