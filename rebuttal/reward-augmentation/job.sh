#!/bin/bash -l
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/cephfs/store/gr-mc2473/eszt2/.hf-cache
export XDG_CACHE_HOME=/cephfs/store/gr-mc2473/eszt2/.cache
task_repo=/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics
task_root="${2:-${TRAITS_CAMPAIGN_ROOT:-$task_repo/results/reward_augmentation_20261107_lambda05}}"
task_scripts="$task_repo/rebuttal/reward-augmentation"
task_python="$task_repo/.venv/bin/python"
export PYTHONPATH="$task_root/source/llm-experiments"
case "${1:-run}" in
    evaluate)
        "$task_python" "$task_scripts/run_task.py" --root "$task_root" --evaluate-only
        ;;
    warmup)
        "$task_python" "$task_scripts/check_reward.py" --source "$PYTHONPATH"
        "$task_python" "$task_scripts/run_task.py" --root "$task_root" --smoke
        test -f "$task_root/smoke_passed.json"
        "$task_python" "$task_scripts/run_task.py" --root "$task_root"
        ;;
    smoke)
        "$task_python" "$task_scripts/check_reward.py" --source "$PYTHONPATH"
        "$task_python" "$task_scripts/run_task.py" --root "$task_root" --smoke
        ;;
    run)
        test -f "$task_root/smoke_passed.json"
        "$task_python" "$task_scripts/run_task.py" --root "$task_root"
        ;;
    plot)
        "$task_python" "$task_scripts/plot_comparison.py" --root "$task_root"
        ;;
esac
