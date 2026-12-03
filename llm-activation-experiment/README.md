# Activation traits

Qwen3.5-2B-Base GRPO on GSM8K, with Qwen-Scope SAE traits. Frozen-trait runs restrict LoRA above the SAE layer; all-layer runs also measure transmission.

## Setup

Use the root environment (`uv sync` at the repository root). Model work requires CUDA, compatible Triton/Flash Linear Attention, cached model/SAE weights and datasets. The independent component check pins both model and SAE revisions and never downloads replacements.

## Offline checks (CPU, no weights)

```bash
cd llm-activation-experiment
python -m experiments.component_check_report
# Copy saved arrays so bootstrap outputs do not overwrite historical summaries:
mkdir -p /tmp/trait-activation-check
cp results/component_check/real_lr1e-4_alllayers/scores.npz /tmp/trait-activation-check/
python -m experiments.run_component_check \
  --config experiments/configs/config_real_lr1e-4_alllayers.yaml \
  --analyse-only --out-dir /tmp/trait-activation-check
```

Report generation uses the standard library and writes `results/component_check/report.md` and `summary_all_runs.csv`. Bootstrap analysis uses the shared environment. Bundled three-seed `scores.npz`, summaries and original manifests retain 512 × 15 A/B/C arrays and run provenance. Selection is `mean(B)-mean(A)`; transmission is `mean(C-B)` with paired B/C resampling. Checkpoints, generated token draws and Slurm logs are not bundled; the generated report describes the original remote measurement artifacts, not all files included here. Absolute paths inside manifests are historical provenance.

## GPU pipeline

```bash
python -m experiments.run_capability_check --config experiments/configs/config.yaml
python -m experiments.run_feature_discovery --config experiments/configs/config.yaml
python -m experiments.run_grpo --config experiments/configs/config.yaml
python -m experiments.run_price_eval --config experiments/configs/config.yaml
```

Use `config_smoke.yaml` for small GPU runs. Outputs are configured under `results/<name>/`. Price evaluation uses fresh samples independent of gradient rollouts.

The independent all-layer selection/transmission check needs the original adapters, pinned snapshots and prompt data:

```bash
python -m experiments.run_component_check \
  --config experiments/configs/config_real_lr1e-4_alllayers.yaml
# On a configured Slurm cluster, submit from this component directory:
mkdir -p results/component_check/slurm_logs
sbatch slurm/component_check.sh
```

Set `HF_HOME` to your existing cache when needed. GPU execution was not rerun during consolidation; offline re-analysis does not verify original model generation.
