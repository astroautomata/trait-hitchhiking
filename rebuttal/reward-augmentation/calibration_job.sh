#!/bin/bash -l
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/cephfs/store/gr-mc2473/eszt2/.hf-cache
export XDG_CACHE_HOME=/cephfs/store/gr-mc2473/eszt2/.cache
task_repo=/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics
task_root="$1"
task_python="$task_repo/.venv/bin/python"
task_scripts="$task_root/tools"
"$task_python" "$task_scripts/check_reward.py" --source "$task_root/source/llm-experiments" --normalization group_std > "$task_root/group_std_check.json"
"$task_python" "$task_scripts/check_reward.py" --source "$task_root/source/llm-experiments" --normalization center_only > "$task_root/center_only_check.json"
"$task_python" "$task_scripts/calibrate_capability.py" --root "$task_root"
