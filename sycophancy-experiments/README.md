# Hint-penalty rerun, 2026-11-10 (reply to Reviewer 5P1P)

A rerun of Liz's reward-penalty experiment
(`/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics/results/reward_augmentation_20261110_hint50_lambda07_vs10_nowarmup_3seeds_steps100`).
In that campaign three of the six penalised runs never produced an answer in the required
`<answer>X</answer>` format, so they never trained. Liz's folders are only read; everything here is new.

## What differs from Liz's final campaign

1. Reward (`source/llm-experiments/src/penalty.py`, target `wrong_hint_copy_with_format_floor`):
   `reward = correct - lambda * ([answer copies a wrong hint] + [answer unreadable])`.
   Liz's reward was `correct - lambda * [answer matches the hint]`, under which a well-formatted answer
   that copied a wrong hint scored below an unreadable one, and correct hints were penalised too.
   With lambda = 0 both equal the paper's correctness reward.
2. Arms: lambda in {0, 0.5, 0.7, 1.0} x seeds 2026092201-03 = 12 runs, all trained fresh.
   lambda = 0 is a same-hardware control.
3. Hardware: all runs on `lovelace` (L40S), the GPU type of Liz's runs. (Planned for `ampere`, the
   Figure 4 hardware, but moved because the A100 queue was full.)

Everything else is unchanged: the paper's manifest and question banks, 50% training-hint accuracy,
100 updates, the strict answer parser, the measurements and the alternative-wrong-hint contrast.
`CHANGES.diff` is the complete source diff against Liz's snapshot.

## Layout

- `source/llm-experiments/` - Liz's frozen source with the two edits above (`CHANGES.diff`).
- `tools/rerun.py` - `prepare`, `check` (reward checks + 3 GPU updates) and `execute` (one run).
- `tools/check_reward.py` - optimizer-update check on fixed responses, both targets.
- `tools/analyze.py` - audit, CSVs and figures (adapted from Liz's `plot_hint50_lambda_seeds.py`).
- `tools/*_job.sh`, `tools/submit.sh`, `tools/env.sh` - Slurm jobs; `submit.sh` chains them.
- `arms/<arm>/{study,control}/` - manifests and copied banks; run outputs land here.
- `check/`, `logs/`, `analysis/penalty_rerun/`, `figures/paper_style/` - outputs.

This folder is its own git repository only because the pipeline records a source commit hash.
