#!/bin/bash -l
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/cephfs/store/gr-mc2473/eszt2/.hf-cache
export XDG_CACHE_HOME=/cephfs/store/gr-mc2473/eszt2/.cache
task_root="$1"
task_python=/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics/.venv/bin/python
task_seed=$((2026092202 + SLURM_ARRAY_TASK_ID))
export PYTHONPATH="$task_root/source/llm-experiments"
"$task_python" "$task_root/tools/check_reward.py" --source "$PYTHONPATH" > "$task_root/logs/reward-check-$task_seed.json"
"$task_python" "$task_root/tools/run_seed_pair.py" --root "$task_root" --seed "$task_seed"
