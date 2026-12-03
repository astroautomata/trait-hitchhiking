#!/bin/bash -l
#SBATCH --job-name=b56-64-screen
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-19%5
#SBATCH --output=larger-model/logs/screen-%A_%a.log
# Screen of 56- and 64-token budgets, five seeds, no hints and 50% hints without a penalty (200 updates). Writes only larger-model/
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}/tools/env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
printf 'Starting run %s on %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$(date -Is)"
"$PY" "$ROOT/larger-model/pilot_screen.py" execute "$ROOT" "$SLURM_ARRAY_TASK_ID"
printf 'Completed run %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(date -Is)"
