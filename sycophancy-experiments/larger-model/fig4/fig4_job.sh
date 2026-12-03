#!/bin/bash
#SBATCH --job-name=fig4-56
#SBATCH --partition=genoa
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=larger-model/fig4/logs/%j.out
set -euo pipefail
ROOT=${SYCOPHANCY_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}}
source $ROOT/tools/env.sh
cd $ROOT/larger-model/fig4
$PY -c "import matplotlib; print('matplotlib', matplotlib.__version__)"
$PY plot_figure4_56.py --seeds 3 --out figures/hint_contrast_56_s3
