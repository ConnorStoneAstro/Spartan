#!/bin/bash
# Run a command with the Spartan environment on Perlmutter's shared interactive queue.
#
#   ./run_interactive.sh <log name> <command ...>
#
# Default is one GPU; DEVICE=cpu gives 8 CPU cores instead. TIME sets the limit (4 h maximum).
# HBM80=1 asks for an 80 GB A100 instead of whichever is free (most have 40 GB). The full DR1
# fit in 64-bit peaked at 53 GB before the calibration bootstrap ran in batches; the peak has
# not been measured on a GPU since.
#
#   ./run_interactive.sh dr1_full python Spartan/nersc/run_dr1.py --out runs/dr1_full
set -euo pipefail

HERE=/global/cfs/cdirs/m1727/cstone/spartan
NAME=$1
shift

if [ "${DEVICE:-gpu}" = gpu ]; then
    RESOURCES="-C gpu${HBM80:+&hbm80g} --gpus 1 -c 32"
else
    RESOURCES="-C cpu -N 1 -n 1 -c 8"
fi

mkdir -p "$HERE/logs"
cd "$HERE"
# shellcheck disable=SC2086
srun -A m1727 -q shared_interactive $RESOURCES -t "${TIME:-01:00:00}" -J "spartan_$NAME" \
    bash -c 'source "$0/venv/bin/activate" && export MPLBACKEND=Agg && "$@"' "$HERE" "$@" \
    2>&1 | tee "logs/$NAME.log"
