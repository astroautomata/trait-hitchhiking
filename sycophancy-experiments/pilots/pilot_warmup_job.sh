#!/bin/bash -l
#SBATCH --job-name=penalty-pilot-warmup
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-2%3
#SBATCH --output=pilots/logs/pilot-warmup-%A_%a.log
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}/tools/env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
printf 'Starting pilot %s on %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$(date -Is)"
"$PY" "$ROOT/pilots/pilot_warmup.py" execute "$ROOT" "$SLURM_ARRAY_TASK_ID"
printf 'Completed pilot %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(date -Is)"
