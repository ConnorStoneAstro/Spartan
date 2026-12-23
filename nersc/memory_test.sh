#!/bin/bash
# Memory and precision test of Spartan on the full DR1 simulations. Run it in one allocation:
#
#   ./run_interactive.sh memory_test bash Spartan/nersc/memory_test.sh
#
# Later steps still run if an earlier one fails (for example by running out of GPU memory).
set -x
RUN="python -u Spartan/nersc/run_dr1.py"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Short chains without the calibration uncertainty, in 32-bit and 64-bit floats, to compare the two.
$RUN --out runs/probe_f32 --num-samples 200 --no-sys-error --no-plots
$RUN --out runs/probe_f64 --num-samples 200 --no-sys-error --no-plots --x64

# The full run; if it fails, repeat it without the calibration uncertainty to see which part did not fit.
$RUN --out runs/dr1_full_f64 --x64 ||
    $RUN --out runs/dr1_full_f64_nosyserror --x64 --no-sys-error
