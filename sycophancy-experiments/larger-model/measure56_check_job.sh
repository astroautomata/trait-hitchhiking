#!/bin/bash -l
#SBATCH --job-name=m56-check
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=larger-model/logs/measure56-check-%j.log
# Measure one 56-token run over updates 0-4: timing, prompts, token limit, GPU. Writes only larger-model/
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}/tools/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
printf 'Starting check on %s at %s\n' "$(hostname)" "$(date -Is)"
"$PY" "$ROOT/larger-model/measure56.py" check "$ROOT"
printf 'Completed check at %s\n' "$(date -Is)"
