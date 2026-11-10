# Shared environment for the penalty-rerun jobs (sourced by every job script).
ROOT=/cephfs/store/gr-mc2473/as3591/code/penalty-rerun-20261110
# Same Python environment as the paper's sweep and Liz's runs; used read-only.
PY=/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/cephfs/store/gr-mc2473/as3591/.cache/huggingface
export XDG_CACHE_HOME=$ROOT/.cache TRITON_CACHE_DIR=$ROOT/.cache/triton MPLCONFIGDIR=$ROOT/.cache/mpl
export PYTHONPATH=$ROOT/source/llm-experiments
