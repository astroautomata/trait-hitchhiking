#!/bin/bash -l
#SBATCH --partition lovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --job-name=comp_check
#SBATCH --output=results/component_check/slurm_logs/comp_check_%A_%a.out

# Inference-only selection/transmission check (no importance weights, no training).
# One array task per all-layers seed replicate, one L40S each, so the three runs
# proceed in parallel. Writes only under results/component_check/<run>/.
set -eo pipefail
CFGS=(config_real_lr1e-4_alllayers config_real_lr1e-4_alllayers_s2 config_real_lr1e-4_alllayers_s3)
CFG=${CFGS[$SLURM_ARRAY_TASK_ID]}
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Submit from llm-activation-experiment; create the log directory before sbatch.
cd "${SLURM_SUBMIT_DIR:-.}"
echo "===== $CFG : component check 0->3 N=512 on $(hostname) $(nvidia-smi -L | head -1) ====="
uv run --no-sync python -m experiments.run_component_check --config experiments/configs/$CFG.yaml "$@"
echo "===== COMPONENT CHECK DONE: $CFG ====="
