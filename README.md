# Trait hitchhiking

Paper code for trait dynamics under GRPO. Canonical repository: [astroautomata/trait-hitchhiking](https://github.com/astroautomata/trait-hitchhiking).

| Component | Scope | Instructions |
| --- | --- | --- |
| `simple-theory/` | Tabular and neural toy models; CPU simulation and Price checks | [Run](simple-theory/README.md) |
| `llm-experiments/` | September arithmetic/sycophancy baseline; data preparation on CPU, model runs on GPU | [Run](llm-experiments/README.md) |
| `sycophancy-experiments/` | Current November sycophancy/reward variants and paper figures | [Run](sycophancy-experiments/README.md) |
| `llm-activation-experiment/` | SAE activation traits; GPU inference/training, saved-score analysis on CPU | [Run](llm-activation-experiment/README.md) |
| `rebuttal/reward-augmentation/` | Historical original reward-augmentation pilots, exact source and preparation inputs | [Archive/run](rebuttal/reward-augmentation/README.md) |

## Setup

Python 3.10+. For the shared theory/activation environment, run `uv sync` at the repository root; activation model runs need a compatible CUDA GPU and Triton/Flash Linear Attention. September has a separate environment: `cd llm-experiments && uv sync`. November setup is documented in its component.

For theory-only CPU use, an existing environment with NumPy, Matplotlib, PyYAML and PyTorch suffices; no model weights are needed. Activation report generation uses only Python's standard library. Saved-score bootstrap analysis uses the shared environment but does not load a model.

Run commands from the component directory unless stated otherwise. Saved plotting inputs and historical source/hash records are retained; checkpoints, model caches and bulk response campaigns are not bundled. Historical absolute paths in provenance describe original runs, not required local locations. GPU execution and scientific-result reproduction are separate from offline smoke checks.
