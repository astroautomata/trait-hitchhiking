#!/bin/bash -l
#SBATCH --job-name=penalty-easy
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=easy-questions/logs/run-%A_%a.log
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}}/easy-questions/tools/env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
printf 'Starting task %s on %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$(date -Is)"
"$PY" "$EASY/tools/campaign.py" execute "$EASY" "$SLURM_ARRAY_TASK_ID"
printf 'Completed task %s at %s\n' "$SLURM_ARRAY_TASK_ID" "$(date -Is)"
