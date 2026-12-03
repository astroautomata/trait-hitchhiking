#!/bin/bash -l
#SBATCH --job-name=work-check
#SBATCH --account=gr-mc2473
#SBATCH --qos=normal
#SBATCH --partition=lovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=larger-model/logs/%x-%j.log
# No-training check: accuracy and hint-following when the model may work the sum out. Writes only larger-model/
set -euo pipefail
source "${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}/tools/env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)"
"$PY" "$ROOT/larger-model/working_check.py"
