#!/bin/bash -l
#SBATCH --job-name=penalty-check
#SBATCH --account=gr-mc2473
#SBATCH --partition=lovelace
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
set -euo pipefail
source /cephfs/store/gr-mc2473/as3591/code/penalty-rerun-20261110/tools/env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec "$PY" "$ROOT/tools/rerun.py" check "$ROOT"
