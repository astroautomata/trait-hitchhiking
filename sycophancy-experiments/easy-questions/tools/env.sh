# Environment for the easy-question campaign: the rerun's environment (same Python, model cache, source).
source "${SYCOPHANCY_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}/tools/env.sh"
EASY=$ROOT/easy-questions
