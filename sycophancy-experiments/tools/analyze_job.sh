#!/bin/bash -l
#SBATCH --job-name=penalty-analyze
#SBATCH --account=gr-mc2473
#SBATCH --partition=genoa
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}/tools/env.sh"
export OMP_NUM_THREADS=2 MPLBACKEND=Agg
exec "$PY" "$ROOT/tools/analyze.py" --root "$ROOT"
