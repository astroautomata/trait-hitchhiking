# Toy theory

Tabular softmax and neural-policy GRPO simulations. `hidden_quality` rewards latent quality, with the unrewarded trait correlated through a common cause; `trait_drives_reward` is the alternative tabular model. See [outline.md](outline.md) for definitions and [project_claim.md](project_claim.md) for interpretation.

## Run (CPU)

Use the root environment (`uv sync` from the repository root), or an existing Python environment with NumPy, Matplotlib, PyYAML and PyTorch.

```bash
cd simple-theory
python run_experiment.py --config configs/config.yaml --mode tabular
python run_experiment.py --config configs/config.yaml --mode neural
python run_sweep.py --config configs/config_sweep.yaml --mode tabular
```

`TrainConfig` controls tabular runs; `NeuralTrainConfig` controls neural runs. For a short smoke run, copy `configs/config.yaml` to `/tmp/toy.yaml`, reduce `TrainConfig.steps` to 10 and `num_runs` to 2, and set `OutputConfig.results_dir` to `/tmp/trait-toy`. Then run:

```bash
python run_experiment.py --config /tmp/toy.yaml --mode tabular
```

Outputs: `<results_dir>/<name>/<mode>/curves.npz`, `metrics.json`, config and PDF/PNG plots. `--replot` redraws existing curves; `--no-price-check` disables accounting diagnostics. The default Price check compares observed drift against exact covariance; sampled estimates also have Monte Carlo error. No model downloads or GPU are required.
