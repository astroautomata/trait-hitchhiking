#!/bin/bash -l
#SBATCH --job-name=m56-plot
#SBATCH --account=gr-mc2473
#SBATCH --partition=genoa
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=larger-model/logs/measure56-plot-%j.log
# Plot observed change against Price for the measured 56-token runs. Writes only larger-model/figures/
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}/tools/env.sh"
export OMP_NUM_THREADS=2 MPLBACKEND=Agg
"$PY" "$ROOT/larger-model/plot_measure56.py" "$ROOT"
