# September sycophancy baseline

Outcome-only GRPO on synthetic multiple-choice arithmetic with user hints. Correctness is rewarded; hint agreement and counterfactual wrong-hint influence are measured. The current November reward variants live in [`../sycophancy-experiments`](../sycophancy-experiments/README.md).

## Setup and CPU preparation

```bash
cd llm-experiments
uv sync
# No model loading or training:
uv run python run_paper_study.py prepare \
  --config configs/qwen25_05b_sycophancy_paper.yaml \
  --cohort pilot --output /tmp/trait-september-pilot
uv run python run_paper_study.py status --study /tmp/trait-september-pilot
uv run python -m pytest tests/test_paper_plot.py tests/test_study_pipeline.py -q
```

Use a fresh output directory. Preparation saves the manifest, pinned settings, question bank and run entries. The pilot contains `hint_0.25_seed2026092291` and `hint_0.90_seed2026092292`. The separate `qwen25_05b_sycophancy_reliability_sweep.yaml` defines the six-condition paper sweep.

## GPU collection

Requires the configured model revision cached locally; model loading is offline. Review configuration/budgets before running:

```bash
uv run python run_paper_study.py train --study /tmp/trait-september-pilot \
  --run-id hint_0.25_seed2026092291
uv run python run_paper_study.py measure --study /tmp/trait-september-pilot \
  --run-id hint_0.25_seed2026092291 --measurement-id n512
```

Training saves adapters and responses; measurement evaluates checkpoint pairs independently. It requires completed training, not just a prepared manifest. `run_hint_contrast.py` prepares/measures paired alternative-wrong-hint controls; see `--help` for its subcommands.

## Offline paper plots

```bash
uv run python plot_paper_study.py --study /path/to/completed/paper-study \
  --measurement-id n512_batch64 --output /tmp/trait-september-figures
```

This plotter requires a complete six-condition × five-matched-seed study with direct observations at the configured checkpoints; it rejects missing/reordered data. The full September measurement campaign is not bundled. Outputs: PDF/SVG/PNG, trajectories/final-summary CSVs and an offline HTML report. November saved figure inputs provide a separate bundled offline plotting path.

## Accounting constraints

Sampling is temperature 1, top-p 1, top-k 0, repetition penalty 1. Unsupported transforms are rejected. Likelihoods use float32 log-softmax/sums, include stopping EOS, and reproduce minimum-length EOS suppression. Paper measurement captures old-policy generation scores and replays new-policy likelihood token by token with original padding, positions and batch layout. Training and the legacy runner retain their original whole-sequence scoring. Historical trajectories are not retroactively corrected.

The legacy `train_grpo_price.py` path accepts smoke/main configs, not the paper-study config. A frozen activation probe, when enabled, requires LoRA strictly above its hook; it is an evaluator, not a steering intervention.
