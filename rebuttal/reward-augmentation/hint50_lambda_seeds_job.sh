#!/bin/bash -l
#SBATCH --job-name=traits-lambda-seeds
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --array=0-2
#SBATCH --export=ALL
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/cephfs/store/gr-mc2473/eszt2/.hf-cache
export XDG_CACHE_HOME=/cephfs/store/gr-mc2473/eszt2/.cache
campaign="${1:?Pass the prepared campaign directory}"
repo=/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics
export PYTHONPATH="$campaign/source/llm-experiments"
exec "$repo/.venv/bin/python" "$campaign/tools/hint50_lambda_seeds.py" execute "$campaign" "$SLURM_ARRAY_TASK_ID"
