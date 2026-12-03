# Hint50: three new 100-update arms

Approved scope: seed `2026092202`, run `hint_0.50_seed2026092202`, exactly three NEW runs on one sequential L40S allocation. No reused training, extra conditions, prompt changes, model changes, seeds, GPU smoke runs or automatic training restarts.

| Arm | Source steps 0–4 | Source steps 5–99 |
| --- | --- | --- |
| control | lambda 0 | lambda 0 |
| warmup5 | lambda 0 | lambda 1 |
| no_warmup | lambda 1 | lambda 1 |

The existing frozen implementation subtracts per-completion hint agreement from correctness **before original group_std normalization**. Each arm calls the unchanged trainer once for all 100 updates, with one continuing AdamW optimizer. Zero reward variation/zero learning is an outcome, not a gate failure.

## Prepare and check locally

```bash
.venv/bin/python rebuttal/reward-augmentation/prepare_hint50_three_arms.py --repo "$PWD"
# Optional: --output /an/unused/local/path (existing roots are refused).
root="$PWD/results/reward_augmentation_20261109_hint50_lambda1_warmup_comparison_seed2026092202_steps100"
.venv/bin/python "$root/tools/test_hint50_three_arms.py" --root "$root" -v
```

Preparation copies the verified November 9 frozen source byte-for-byte and its original paper manifest; selects the existing 50% paper entry; copies the universal paper and alternative-wrong-hint banks from the November 8 campaign. The paper plotting reference is copied from the previous frozen campaign, with no remote access. Preparation checks all 100 question/hint batches and exact paper config equivalence except the two penalty schedule fields. Relative source links and warm-up references survive moving the complete campaign. `preflight.json` hashes source, tools, manifests, banks, scopes and all generated training batches. It records runtime gates as pending, not passed.

## Main-agent submission only

Prepare again in the remote checkout with `--repo` set to that checkout (or transfer the entire prepared campaign). Use the frozen job and pass the campaign as a positional argument. This command is documentation, not an executed submission:

```bash
sbatch --export=ALL --output="$root/logs/run-%j.log" "$root/tools/hint50_three_arms_job.sh" "$root"
```

The `bash -l` job requests one Lovelace GPU, four CPUs, 64 GB, eight-hour time limit, no array; uses the previous offline HF cache and remote `.venv`. No scheduler polling. The CPU reward check uses fixed synthetic tensors, not model training.

## Gates, recovery and evidence

- Source/tool/input hashes checked at runtime. An exclusive per-arm attempt record prevents training relaunch even if failure precedes creation of its run directory. A failed/incomplete training stage stops; never delete its record or restart it automatically.
- Before any held-out evaluation, reuse `run_task.verify_warmup` to compare control/warmup5 raw batches 0–4, metrics 0–4 and adapter checkpoints 0–5 exactly (only checkpoint metadata hashes are ignored in raw records, as in the original helper). Compare all three initial adapter weight hashes. Require actual L40S and pinned model revision.
- Independently parse all 38,400 actual training completions. Check question/hint sequences, actual configs, checkpoint bindings, strict correctness/agreement, logged coefficients and reward arithmetic. `training_audit.json` records runtime and initial hashes; `training_step_diagnostics.csv` records each step's nonzero reward-variation groups, loss, strict answer rates and letter counts. Gradient nonzero is not required or inferred from reward variation.
- Original evaluations: 512 held-out questions, two completions each, observed every five updates, Price each update, four original distributions and both wrong-hint variants. After evaluation, compare every checkpoint-0 observed record across all arms and checkpoint-5 records across control/warmup5. Failures stop analysis and leave evidence in `status.json`; no automatic training retry.
- Completed stages are reused. To recover evaluation only after investigation, run `run_hint50_three_arms.py --root "$root" --evaluate-only` in the same GPU environment (or pass `--evaluate-only` after the positional campaign to the job). It first requires all three training stages complete, re-runs all training gates, preserves completed evaluation stages, and archives incomplete evaluation directories under `failed_evaluation_attempts/` before re-evaluating only those stages. It never resumes/restarts training. CPU analysis can be rerun with `analyze_hint50_three_arms.py --root "$root"` after runtime gates pass.

## Analysis outputs

`analysis/strict_trajectories.csv`: all 101 strict observed/Price contrast records per arm. `metrics.csv` and `contrasts.csv`: both parsers, all 21 observed checkpoints, all five distributions. `final_comparison.csv`, `summary.json`, `examples.json`, `verification.json`: final outcomes, letter counts, accuracy/unparsed/agreement rates, recovered and rejected response examples, input hashes and strict recomputation checks.

The contrast always uses the **original wrong choice in both hint variants**. Plot `T(t)-T(0)`, not raw agreement. Strict reconstruction uses the existing raw Price analyzer and verifies recomputed observed scores against saved metrics/contrasts. Diagnostic preserves the first valid answer tag; only if absent, accept a whole response matching `\s*([ABCD])\.?\s*`, case-insensitive. Re-score initialization independently. Letter-plus-number and unfinished answers remain unparsed.

`figures/paper_style/hint_contrast_strict.{png,pdf,svg}`: three shared-axis panels, exact paper blue `#2463b4` observed and orange `#d86a22` Price. `hint_contrast_diagnostic_observed.{png,pdf,svg}`: diagnostic observed curves **alone**, never paired with unchanged strict Price. Single seed, no mean/CI. The plotters refuse incomplete production data. Existing results/figures are never modified. Suppression alone is not evidence of improved arithmetic: report formatting collapse and constant-answer behavior alongside accuracy.

No new training measurements exist until the main agent submits and all runtime gates pass. Local CPU checks cannot establish matching stochastic GPU trajectories, L40S runtime or final outcomes.
