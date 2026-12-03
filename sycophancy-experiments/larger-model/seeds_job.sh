#!/bin/bash -l
#SBATCH --job-name=b48-seeds
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-11%4
#SBATCH --output=larger-model/logs/b48-seeds-%A_%a.log
# Five-seed check of the 48-token, 50%-hint runs (200 updates). Writes only larger-model/
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}/tools/env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
printf 'Starting run %s on %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$(date -Is)"
"$PY" "$ROOT/larger-model/pilot_seeds.py" execute "$ROOT" "$SLURM_ARRAY_TASK_ID"
printf 'Completed run %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(date -Is)"
