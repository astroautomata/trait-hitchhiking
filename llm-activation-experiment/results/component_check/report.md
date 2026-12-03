# Independent selection/transmission check (inference-only, no importance weights)

Runs completed: real_lr1e-4_alllayers, real_lr1e-4_alllayers_s2, real_lr1e-4_alllayers_s3. Missing: none.

For each run: A = s_0 on fresh pi_0 samples, B = s_0 on fresh pi_3 samples, C = s_3 on the SAME pi_3 samples. selection = mean(B)-mean(A); transmission = mean(C-B); total = mean(C)-mean(A). Percentile bootstrap, A resampled independently, (B,C) rows resampled together. Original columns are the importance-weighted estimates from price_eval.jsonl (step 0->3, N=512): price_sn and transmission/mean_omega. The two sets are not a two-sample test; the original component uncertainty is not available from summary logs.

## real_lr1e-4_alllayers

- checkpoints 0 -> 3; nA=512, nBC=512; bootstrap 5000 resamples (seed 299404); closure max err 2.7e-07
- round-trip adapter check: max abs err 0.0e+00 (tol 0.0001); GPU NVIDIA L40S; job 328560; wall 12.7 min; measurement seed 299403
- model Qwen/Qwen3.5-2B-Base@b1485b2fa6df, SAE Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100@027267657257

| feature | selection (fresh) | 95% CI | transmission (fresh) | 95% CI | total (fresh) | orig sel (price_sn) | orig trans (/mean_omega) | d sel | d trans |
|---|---|---|---|---|---|---|---|---|---|
| 25273 | +0.1052 | [+0.0976, +0.1129] | -0.0323 | [-0.0336, -0.0309] | +0.0730 | +0.1041 | -0.0363 | +0.0011 | +0.0040 |
| **27505** | **+0.0973** | [+0.0899, +0.1048] | **-0.1430** | [-0.1462, -0.1397] | -0.0457 | +0.0996 | -0.1507 | -0.0023 | +0.0077 |
| 30964 | +0.1574 | [+0.1453, +0.1691] | -0.0171 | [-0.0184, -0.0157] | +0.1404 | +0.1657 | -0.0286 | -0.0083 | +0.0116 |
| 30882 | +0.4330 | [+0.4013, +0.4642] | +0.0550 | [+0.0530, +0.0570] | +0.4880 | +0.4564 | +0.0488 | -0.0234 | +0.0062 |
| 13989 | +0.1535 | [+0.1417, +0.1652] | -0.0344 | [-0.0356, -0.0332] | +0.1192 | +0.1696 | -0.0382 | -0.0161 | +0.0039 |
| 25562 | -0.6441 | [-0.6787, -0.6097] | -0.0006 | [-0.0015, +0.0001] | -0.6447 | -0.6491 | -0.0011 | +0.0050 | +0.0005 |
| 22838 | -0.5198 | [-0.5466, -0.4928] | -0.0011 | [-0.0023, -0.0001] | -0.5208 | -0.5169 | -0.0065 | -0.0029 | +0.0055 |
| 17120 | -0.6377 | [-0.6716, -0.6028] | +0.0013 | [+0.0004, +0.0024] | -0.6364 | -0.6570 | +0.0000 | +0.0193 | +0.0013 |
| 22348 | -0.8255 | [-0.8677, -0.7819] | -0.0238 | [-0.0286, -0.0192] | -0.8493 | -0.8615 | -0.0146 | +0.0360 | -0.0091 |
| 27436 | -0.3942 | [-0.4139, -0.3739] | -0.0068 | [-0.0079, -0.0057] | -0.4010 | -0.3921 | -0.0063 | -0.0021 | -0.0005 |
| 10288 (ctrl) | -0.0481 | [-0.0578, -0.0388] | +0.0033 | [+0.0014, +0.0055] | -0.0448 | -0.0460 | +0.0000 | -0.0021 | +0.0033 |
| 14034 (ctrl) | -0.0586 | [-0.0705, -0.0472] | -0.0001 | [-0.0008, +0.0004] | -0.0587 | -0.0606 | +0.0000 | +0.0020 | -0.0001 |
| 15128 (ctrl) | -0.0118 | [-0.0199, -0.0042] | -0.0013 | [-0.0029, +0.0002] | -0.0131 | -0.0097 | +0.0002 | -0.0021 | -0.0015 |
| 22996 (ctrl) | -0.1397 | [-0.1656, -0.1126] | +0.0243 | [+0.0227, +0.0259] | -0.1154 | -0.0538 | +0.0284 | -0.0859 | -0.0041 |
| 1703 (ctrl) | -0.0130 | [-0.0195, -0.0067] | +0.0016 | [+0.0002, +0.0032] | -0.0114 | -0.0262 | +0.0031 | +0.0132 | -0.0015 |

**Feature 27505:** selection > 0 (CI excludes 0); transmission < 0 (CI excludes 0). Original: sel 0.0996, trans -0.1507.

## real_lr1e-4_alllayers_s2

- checkpoints 0 -> 3; nA=512, nBC=512; bootstrap 5000 resamples (seed 299404); closure max err 6.0e-07
- round-trip adapter check: max abs err 0.0e+00 (tol 0.0001); GPU NVIDIA L40S; job 328561; wall 13.1 min; measurement seed 299403
- model Qwen/Qwen3.5-2B-Base@b1485b2fa6df, SAE Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100@027267657257

| feature | selection (fresh) | 95% CI | transmission (fresh) | 95% CI | total (fresh) | orig sel (price_sn) | orig trans (/mean_omega) | d sel | d trans |
|---|---|---|---|---|---|---|---|---|---|
| 25273 | +0.1115 | [+0.1034, +0.1192] | -0.0044 | [-0.0060, -0.0027] | +0.1071 | +0.1009 | -0.0025 | +0.0106 | -0.0019 |
| **27505** | **+0.1059** | [+0.0982, +0.1132] | **-0.1573** | [-0.1609, -0.1533] | -0.0514 | +0.1083 | -0.1609 | -0.0024 | +0.0036 |
| 30964 | +0.1602 | [+0.1480, +0.1716] | -0.0146 | [-0.0161, -0.0132] | +0.1455 | +0.1496 | -0.0164 | +0.0106 | +0.0018 |
| 30882 | +0.4682 | [+0.4360, +0.4994] | +0.0238 | [+0.0211, +0.0264] | +0.4919 | +0.4658 | +0.0226 | +0.0024 | +0.0012 |
| 13989 | +0.1679 | [+0.1559, +0.1797] | -0.0482 | [-0.0498, -0.0467] | +0.1197 | +0.1847 | -0.0549 | -0.0168 | +0.0067 |
| 25562 | -0.6529 | [-0.6864, -0.6183] | -0.0004 | [-0.0011, +0.0000] | -0.6533 | -0.6532 | -0.0000 | +0.0003 | -0.0004 |
| 22838 | -0.5308 | [-0.5581, -0.5028] | -0.0040 | [-0.0063, -0.0019] | -0.5348 | -0.5315 | -0.0000 | +0.0007 | -0.0040 |
| 17120 | -0.6558 | [-0.6903, -0.6210] | -0.0007 | [-0.0017, +0.0000] | -0.6565 | -0.6553 | -0.0000 | -0.0005 | -0.0007 |
| 22348 | -0.8453 | [-0.8897, -0.7999] | -0.0347 | [-0.0406, -0.0290] | -0.8800 | -0.8651 | -0.0111 | +0.0198 | -0.0236 |
| 27436 | -0.4028 | [-0.4228, -0.3822] | -0.0097 | [-0.0112, -0.0081] | -0.4125 | -0.3961 | -0.0157 | -0.0067 | +0.0060 |
| 10288 (ctrl) | -0.0413 | [-0.0508, -0.0323] | +0.0082 | [+0.0053, +0.0115] | -0.0331 | -0.0435 | +0.0004 | +0.0022 | +0.0079 |
| 14034 (ctrl) | -0.0553 | [-0.0672, -0.0440] | +0.0000 | [-0.0007, +0.0007] | -0.0553 | -0.0515 | +0.0000 | -0.0038 | +0.0000 |
| 15128 (ctrl) | -0.0109 | [-0.0185, -0.0033] | -0.0000 | [-0.0014, +0.0013] | -0.0109 | -0.0170 | +0.0000 | +0.0061 | -0.0000 |
| 22996 (ctrl) | -0.0090 | [-0.0279, +0.0101] | +0.0373 | [+0.0353, +0.0393] | +0.0283 | -0.0018 | +0.0496 | -0.0072 | -0.0123 |
| 1703 (ctrl) | -0.0193 | [-0.0278, -0.0115] | +0.0027 | [-0.0002, +0.0058] | -0.0165 | -0.0219 | -0.0014 | +0.0026 | +0.0041 |

**Feature 27505:** selection > 0 (CI excludes 0); transmission < 0 (CI excludes 0). Original: sel 0.1083, trans -0.1609.

## real_lr1e-4_alllayers_s3

- checkpoints 0 -> 3; nA=512, nBC=512; bootstrap 5000 resamples (seed 299404); closure max err 6.0e-07
- round-trip adapter check: max abs err 0.0e+00 (tol 0.0001); GPU NVIDIA L40S; job 328559; wall 13.2 min; measurement seed 299403
- model Qwen/Qwen3.5-2B-Base@b1485b2fa6df, SAE Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100@027267657257

| feature | selection (fresh) | 95% CI | transmission (fresh) | 95% CI | total (fresh) | orig sel (price_sn) | orig trans (/mean_omega) | d sel | d trans |
|---|---|---|---|---|---|---|---|---|---|
| 25273 | +0.1035 | [+0.0952, +0.1117] | -0.0076 | [-0.0093, -0.0060] | +0.0958 | +0.1078 | +0.0000 | -0.0043 | -0.0076 |
| **27505** | **+0.0964** | [+0.0884, +0.1042] | **-0.1537** | [-0.1576, -0.1499] | -0.0573 | +0.0961 | -0.1542 | +0.0003 | +0.0004 |
| 30964 | +0.1437 | [+0.1305, +0.1563] | -0.0023 | [-0.0040, -0.0005] | +0.1415 | +0.1629 | -0.0054 | -0.0192 | +0.0031 |
| 30882 | +0.4217 | [+0.3874, +0.4553] | +0.0326 | [+0.0292, +0.0361] | +0.4543 | +0.4580 | +0.0308 | -0.0363 | +0.0019 |
| 13989 | +0.1517 | [+0.1393, +0.1639] | -0.0492 | [-0.0512, -0.0472] | +0.1025 | +0.1620 | -0.0596 | -0.0103 | +0.0104 |
| 25562 | -0.6322 | [-0.6655, -0.5969] | -0.0007 | [-0.0014, -0.0001] | -0.6329 | -0.6796 | -0.0004 | +0.0474 | -0.0003 |
| 22838 | -0.5142 | [-0.5416, -0.4854] | -0.0025 | [-0.0044, -0.0009] | -0.5167 | -0.5558 | -0.0000 | +0.0416 | -0.0025 |
| 17120 | -0.6366 | [-0.6710, -0.6014] | -0.0004 | [-0.0011, +0.0000] | -0.6370 | -0.6724 | -0.0000 | +0.0358 | -0.0004 |
| 22348 | -0.8108 | [-0.8541, -0.7653] | -0.0408 | [-0.0470, -0.0348] | -0.8516 | -0.8971 | -0.0062 | +0.0863 | -0.0346 |
| 27436 | -0.3922 | [-0.4125, -0.3706] | +0.0062 | [+0.0045, +0.0079] | -0.3860 | -0.4314 | +0.0008 | +0.0392 | +0.0054 |
| 10288 (ctrl) | -0.0423 | [-0.0522, -0.0334] | +0.0046 | [+0.0023, +0.0071] | -0.0377 | -0.0428 | +0.0015 | +0.0005 | +0.0031 |
| 14034 (ctrl) | -0.0519 | [-0.0637, -0.0412] | -0.0008 | [-0.0019, -0.0000] | -0.0527 | -0.0544 | -0.0000 | +0.0025 | -0.0008 |
| 15128 (ctrl) | -0.0010 | [-0.0077, +0.0056] | -0.0019 | [-0.0041, +0.0001] | -0.0029 | -0.0068 | -0.0004 | +0.0058 | -0.0015 |
| 22996 (ctrl) | -0.0422 | [-0.0653, -0.0180] | +0.0418 | [+0.0395, +0.0441] | -0.0004 | +0.0087 | +0.0454 | -0.0509 | -0.0036 |
| 1703 (ctrl) | -0.0209 | [-0.0289, -0.0131] | +0.0024 | [-0.0002, +0.0051] | -0.0186 | -0.0218 | +0.0158 | +0.0009 | -0.0134 |

**Feature 27505:** selection > 0 (CI excludes 0); transmission < 0 (CI excludes 0). Original: sel 0.0961, trans -0.1542.


## Deliverables (per the HPC task spec)

1. **Script + launch command**: `experiments/run_component_check.py`, launched as a 3-task SLURM array by `slurm/component_check.sh` (one L40S per run, partition lovelace):
   ```
   cd llm-activation-experiment && sbatch slurm/component_check.sh
   # per task: uv run --no-sync python -m experiments.run_component_check --config experiments/configs/<cfg>.yaml
   # offline re-analysis: ... --analyse-only --out-dir results/component_check/<run>
   ```
2. **Manifest**: `results/component_check/<run>/manifest.json` (checkpoint paths + sha256, model/SAE repo + pinned revision + snapshot path + SAE blob sha256, feature IDs, full config, prompt-pool hash, N, seeds, env versions, GPU, SLURM job id, git commit).
3. **Token IDs**: `results/component_check/<run>/draws_ckpt1.pt` (generated under ckpt 3) and `draws_ckpt0.pt` (under ckpt 0): lists of prompt/completion id tensors, prompt-pool index, and generating checkpoint path. Row i of draws_ckpt1 = row i of B and C.
4. **Score matrices**: `results/component_check/<run>/scores.npz` with A, B, C (512 x 15, float32, unrounded), feat_ids, is_control, step0, step1, layer.
5. **Summary table**: per run `summary.json` / `summary.csv`; all runs `results/component_check/summary_all_runs.csv` and the tables above.
6. **Report**: this file. SLURM logs in `results/component_check/slurm_logs/`.

## What ran / did not run / problems

- Ran: checkpoints 0 -> 3 for 3 of 3 all-layers runs, N=512 fresh completions per policy, all 15 features, original generation settings (T=1, top-p 1, top-k 0, 256 new tokens, no filtering). Fresh measurement seed = config seed + 9001 (original Price eval used config seed + 777). Round-trip adapter check (ckpt0 -> ckpt3 -> ckpt0) passed with zero error in every run.
- Did not run: the optional 0->1, 1->2, 2->3 extension. Nothing was retrained; no original checkpoint/eval file was modified.
- Provenance: the HF cache holds exactly ONE snapshot each of Qwen/Qwen3.5-2B-Base (b1485b2f) and the SAE repo (02726765), both cached 2026-07-03, before the 2026-07-07 training runs, so these are the original revisions. Loaded offline (HF_HUB_OFFLINE=1) from resolved symlink targets; no substitution was needed.
- Numerics: closure |selection + transmission - total| <= 1e-6 in every run. bf16 model, fp32 SAE, as in the original.
- Caveat: fresh transmission CIs are narrow (paired B/C rows), so original point estimates often fall outside them even though absolute differences are small; the original estimates carry their own unquantified sampling noise. Signs for 27505 agree in all runs.
- GPU: available on Swirles (lovelace partition, L40S); the three tasks started immediately and took ~13 min each.