#!/bin/bash -l
#SBATCH --job-name=m56
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --array=0-10%5
#SBATCH --output=larger-model/logs/measure56-%A_%a.log
# Price and observed wrong-hint influence, updates 0-100, for eleven 56-token runs. Writes only larger-model/
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}/tools/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
printf 'Starting run %s on %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$(date -Is)"
"$PY" "$ROOT/larger-model/measure56.py" execute "$ROOT" "$SLURM_ARRAY_TASK_ID"
printf 'Completed run %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(date -Is)"
