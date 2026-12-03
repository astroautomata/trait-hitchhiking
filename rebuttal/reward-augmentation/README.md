# Historical reward augmentation

Original September-based reward-augmentation pilots and November 7–10 follow-ups. The current paper implementation is [`../../sycophancy-experiments`](../../sycophancy-experiments/README.md); these scripts retain the earlier experimental definitions, not a second current runner.

## Original preparation (CPU, no model)

From the repository root, using the September environment or an existing environment with its runtime dependencies:

```bash
python rebuttal/reward-augmentation/prepare_experiment.py \
  --root results/reward-augmentation-local --penalty 0.5
python rebuttal/reward-augmentation/check_reward.py \
  --source results/reward-augmentation-local/source/llm-experiments
```

Use a **new directory inside the Git checkout**: the frozen upstream provenance collector runs Git from its copied source directory, so an arbitrary `/tmp` campaign is not supported. Preparation verifies the exact source snapshot, applies exact-match reward patches, checks both bank hashes and all 1,800 training batches, and copies the 18 selected baseline trajectories. No completed training statuses are fabricated. The checker compares optimizer updates against independently calculated agreement-penalty rewards at lambda 0, 0.5, 0.9 and 1.

The original penalty is `correctness - lambda * output_agreement`. It is not the current format-floor or wrong-hint-copy target. Training/measurement requires cached model weights and a GPU; preparation alone does not produce a trained campaign.

## Bundled inputs and provenance

`inputs/paper_sweep_20260922/` contains the original study manifest/bank and only the 18 selected runs' training/measurement metrics. `inputs/hint_contrast_20260923/` contains the original control manifest, three-seed design, selected contrast summaries, and the exact source files listed by `source_snapshot.json` (base commit `586c261381c5812a11392bdbdb216fb10a13a89b`, uncommitted snapshot). These files came read-only from Adil's Swirles checkout at `/cephfs/store/gr-mc2473/as3591/code/grpo-trait-dynamics/results/`.

The small exact source snapshot is intentional: `prepare_experiment.py` verifies every listed SHA-256 and patches exact fragments. Substituting today's September/November source would break those bindings. Original source, lock metadata and hashes remain unchanged. Only the outer preparation paths now resolve bundled inputs; the pilot plotter uses its adjacent bundled style assets. Checkpoints, response pools and full result campaigns are excluded.

## Archival-only follow-ups

The other preparation, scheduler, training, rescoring and plot scripts are retained from the local read-only `rebuttal/reward-augmentation` source. They depend on earlier campaign outputs (including verified warm-up pairs, raw responses and adapters), which are **not bundled**. In particular `prepare_warmup.py`, `prepare_early_warmup.py`, `prepare_three_seed_pilot.py`, `prepare_signal_calibration.py`, `prepare_hint50_three_arms.py` and `hint50_lambda_seeds.py` are historical campaign transformations, not fresh-checkout entrypoints. Their original campaign paths and integrity checks are retained; do not launch the archived scheduler scripts on a new installation. Use the current November component for portable preparation and saved paper figures.
