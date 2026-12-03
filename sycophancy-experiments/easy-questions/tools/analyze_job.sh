#!/bin/bash -l
#SBATCH --job-name=penalty-easy-analyze
#SBATCH --account=gr-mc2473
#SBATCH --partition=genoa
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=easy-questions/logs/analyze-%j.log
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}}/easy-questions/tools/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PY" "$EASY/tools/analyze.py" --root "$EASY"
