# Sycophancy experiments

November Figure 4 workflow: Qwen2.5-0.5B-Instruct, medium arithmetic, a working instruction and **56 completion tokens**. Six hint conditions × five seeds train for 200 updates; measurement covers updates 0–100. This sweep uses **lambda zero**. The separate November 10 penalty rerun corrects the reward to penalize wrong-hint copying and invalid answers.

## Setup

Run from this directory:

```bash
uv sync --project source/llm-experiments
PY="$PWD/source/llm-experiments/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
```

## CPU preparation and saved Figure 4

Use a fresh scratch directory. Keep the frozen source inside its Git checkout so provenance checks work:

```bash
scratch=$(mktemp -d /tmp/sycophancy-prepare.XXXXXX)
mkdir -p "$scratch/larger-model" "$scratch/arms/lambda00/study"
cp larger-model/*.py "$scratch/larger-model/"
ln -s "$PWD/larger-model/source-nofloor" "$scratch/larger-model/source-nofloor"
cp arms/lambda00/study/manifest.json "$scratch/arms/lambda00/study/"
"$PY" "$scratch/larger-model/pilot_screen.py" prepare "$scratch"
"$PY" "$scratch/larger-model/pilot_hints56.py" prepare "$scratch"
"$PY" "$scratch/larger-model/pilot_hints56_low.py" prepare "$scratch"
"$PY" larger-model/fig4/plot_figure4_56.py --seeds 5 --out /tmp/figure4-56
```

Preparation creates the 30 current studies plus ten 64-token screen controls. The 30 bundled measurement JSONs reproduce the PDF/PNG without weights. Direct reward checks also run on CPU:

```bash
for source in source/llm-experiments larger-model/source-nofloor/llm-experiments; do
  for target in agreement wrong_hint_copy_with_format_floor; do
    "$PY" tools/check_reward.py --source "$source" --target "$target"
  done
done
```

## Model runs

The pilot scripts accept `execute ROOT INDEX`. Training requires a GPU and the model cached at the manifest's pinned revision. `larger-model/measure56.py prepare ROOT` requires all 30 completed training runs and their original integrity records; it is not an offline smoke check.

`source-worked` adds the working instruction; `source-nofloor` adds the optional `wrong_hint_copy` reward target; `source-measure` adds bounded-step measurement. The current sweep selects the format-floor target with lambda zero. Earlier pilots, mixed variants and patch scripts are retained separately.

`tools/rerun.py` preserves the earlier penalized campaign. Its `prepare ROOT --liz-campaign FROZEN_CAMPAIGN` requires that external historical campaign; `check ROOT` includes GPU training. Do not confuse it with the direct CPU checks above. Job scripts accept `SYCOPHANCY_ROOT`, `PY` and cache overrides; submit from the campaign root and create its log directories first.

See [SOURCE.md](SOURCE.md) for provenance, exclusions and validation. GPU execution was not rerun during consolidation.
