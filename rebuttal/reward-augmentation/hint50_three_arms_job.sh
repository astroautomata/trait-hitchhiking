#!/bin/bash -l
#SBATCH --job-name=traits-hint50-three-arms
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --export=ALL
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/cephfs/store/gr-mc2473/eszt2/.hf-cache
export XDG_CACHE_HOME=/cephfs/store/gr-mc2473/eszt2/.cache
task_root="${1:?Pass the prepared campaign path}"
task_python=/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics/.venv/bin/python
export PYTHONPATH="$task_root/source/llm-experiments"
"$task_python" "$task_root/tools/check_reward.py" --source "$PYTHONPATH" > "$task_root/logs/reward-check-${SLURM_JOB_ID}.json"
"$task_python" "$task_root/tools/run_hint50_three_arms.py" --root "$task_root" "${@:2}"
