# Shared environment for the penalty-rerun jobs (sourced by every job script).
ROOT=${SYCOPHANCY_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$ROOT/.cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$XDG_CACHE_HOME/mpl}
export PYTHONPATH=$ROOT/source/llm-experiments
