#!/bin/bash -l
#SBATCH --job-name=traits-lambda-plots
#SBATCH --account=gr-mc2473
#SBATCH --partition=genoa
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --export=ALL
set -euo pipefail
campaign="${1:?Pass the prepared campaign directory}"
repo=/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/traits-mpl-${SLURM_JOB_ID}"
exec "$repo/.venv/bin/python" "$campaign/tools/plot_hint50_lambda_seeds.py" --root "$campaign"
