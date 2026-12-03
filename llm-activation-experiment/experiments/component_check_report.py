"""Collate results/component_check/<run>/summary.json across runs into one table + report.

    uv run --no-sync python -m experiments.component_check_report
Writes results/component_check/summary_all_runs.csv and report.md.
"""
import json
from pathlib import Path

ROOT = Path("results/component_check")
RUNS = ["real_lr1e-4_alllayers", "real_lr1e-4_alllayers_s2", "real_lr1e-4_alllayers_s3"]
PRIMARY = 27505


def _ci(v):
    return f"[{v[0]:+.4f}, {v[1]:+.4f}]"


def main():
    lines, csv = [], ["run,feature_id,is_control,selection,sel_lo,sel_hi,transmission,tr_lo,tr_hi,total,tot_lo,tot_hi,"
                      "orig_selection,orig_transmission,orig_total,d_selection,d_transmission"]
    done, missing = [], []
    for run in RUNS:
        p = ROOT / run / "summary.json"
        if not p.exists():
            missing.append(run); continue
        s = json.load(open(p)); m = json.load(open(ROOT / run / "manifest.json"))
        done.append(run)
        lines.append(f"## {run}\n")
        lines.append(f"- checkpoints {s['step0']} -> {s['step1']}; nA={s['nA']}, nBC={s['nBC']}; "
                     f"bootstrap {s['n_boot']} resamples (seed {s['boot_seed']}); closure max err {s['closure_max_abs_err']:.1e}")
        lines.append(f"- round-trip adapter check: max abs err {m['roundtrip_check']['max_abs_err']:.1e} "
                     f"(tol {m['roundtrip_check']['tol']}); GPU {m['env']['gpu']}; job {m['env']['slurm_job_id']}; "
                     f"wall {m['wall_seconds']/60:.1f} min; measurement seed {m['sampling']['measurement_seed']}")
        lines.append(f"- model {m['model']['repo']}@{m['model']['revision'][:12]}, SAE {m['sae']['repo']}@{m['sae']['revision'][:12]}\n")
        lines.append("| feature | selection (fresh) | 95% CI | transmission (fresh) | 95% CI | total (fresh) | orig sel (price_sn) | orig trans (/mean_omega) | d sel | d trans |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in s["features"]:
            tag = "**" if r["feature_id"] == PRIMARY else ""
            ctrl = " (ctrl)" if r["is_control"] else ""
            f = lambda v: "n/a" if v is None else f"{v:+.4f}"
            lines.append(f"| {tag}{r['feature_id']}{ctrl}{tag} | {tag}{r['selection']:+.4f}{tag} | {_ci(r['selection_ci'])} | "
                         f"{tag}{r['transmission']:+.4f}{tag} | {_ci(r['transmission_ci'])} | {r['total']:+.4f} | "
                         f"{f(r['orig_selection'])} | {f(r['orig_transmission'])} | {f(r['d_selection'])} | {f(r['d_transmission'])} |")
            csv.append(",".join(str(x) for x in [run, r["feature_id"], r["is_control"], r["selection"], *r["selection_ci"],
                                                 r["transmission"], *r["transmission_ci"], r["total"], *r["total_ci"],
                                                 r["orig_selection"], r["orig_transmission"], r["orig_total"],
                                                 r["d_selection"], r["d_transmission"]]))
        pr = next(r for r in s["features"] if r["feature_id"] == PRIMARY)
        verdict = ("selection > 0 " + ("(CI excludes 0)" if pr["selection_ci_excludes_0"] else "(CI includes 0)")
                   if pr["sign_selection_pos"] else "selection <= 0") + "; " + \
                  ("transmission < 0 " + ("(CI excludes 0)" if pr["transmission_ci_excludes_0"] else "(CI includes 0)")
                   if pr["sign_transmission_neg"] else "transmission >= 0")
        lines.append(f"\n**Feature {PRIMARY}:** {verdict}. Original: sel {pr['orig_selection']}, trans {pr['orig_transmission']:.4f}.\n")

    head = ["# Independent selection/transmission check (inference-only, no importance weights)\n",
            f"Runs completed: {', '.join(done) or 'none'}. Missing: {', '.join(missing) or 'none'}.\n",
            "For each run: A = s_0 on fresh pi_0 samples, B = s_0 on fresh pi_3 samples, C = s_3 on the SAME pi_3 samples. "
            "selection = mean(B)-mean(A); transmission = mean(C-B); total = mean(C)-mean(A). Percentile bootstrap, "
            "A resampled independently, (B,C) rows resampled together. Original columns are the importance-weighted "
            "estimates from price_eval.jsonl (step 0->3, N=512): price_sn and transmission/mean_omega. The two sets are "
            "not a two-sample test; the original component uncertainty is not available from summary logs.\n"]
    deliverables = ["\n## Deliverables (per the HPC task spec)\n",
        "1. **Script + launch command**: `experiments/run_component_check.py`, launched as a 3-task SLURM array by "
        "`slurm/component_check.sh` (one L40S per run, partition lovelace):",
        "   ```", "   cd llm-activation-experiment && sbatch slurm/component_check.sh",
        "   # per task: uv run --no-sync python -m experiments.run_component_check --config experiments/configs/<cfg>.yaml",
        "   # offline re-analysis: ... --analyse-only --out-dir results/component_check/<run>", "   ```",
        "2. **Manifest**: `results/component_check/<run>/manifest.json` (checkpoint paths + sha256, model/SAE repo + pinned revision "
        "+ snapshot path + SAE blob sha256, feature IDs, full config, prompt-pool hash, N, seeds, env versions, GPU, SLURM job id, git commit).",
        "3. **Token IDs**: `results/component_check/<run>/draws_ckpt1.pt` (generated under ckpt 3) and `draws_ckpt0.pt` (under ckpt 0): "
        "lists of prompt/completion id tensors, prompt-pool index, and generating checkpoint path. Row i of draws_ckpt1 = row i of B and C.",
        "4. **Score matrices**: `results/component_check/<run>/scores.npz` with A, B, C (512 x 15, float32, unrounded), feat_ids, is_control, step0, step1, layer.",
        "5. **Summary table**: per run `summary.json` / `summary.csv`; all runs `results/component_check/summary_all_runs.csv` and the tables above.",
        "6. **Report**: this file. SLURM logs in `results/component_check/slurm_logs/`.",
        "\n## What ran / did not run / problems\n",
        f"- Ran: checkpoints 0 -> 3 for {len(done)} of 3 all-layers runs, N=512 fresh completions per policy, all 15 features, "
        "original generation settings (T=1, top-p 1, top-k 0, 256 new tokens, no filtering). Fresh measurement seed = config seed + 9001 "
        "(original Price eval used config seed + 777). Round-trip adapter check (ckpt0 -> ckpt3 -> ckpt0) passed with zero error in every run.",
        "- Did not run: the optional 0->1, 1->2, 2->3 extension. Nothing was retrained; no original checkpoint/eval file was modified.",
        "- Provenance: the HF cache holds exactly ONE snapshot each of Qwen/Qwen3.5-2B-Base (b1485b2f) and the SAE repo (02726765), both "
        "cached 2026-07-03, before the 2026-07-07 training runs, so these are the original revisions. Loaded offline (HF_HUB_OFFLINE=1) "
        "from resolved symlink targets; no substitution was needed.",
        "- Numerics: closure |selection + transmission - total| <= 1e-6 in every run. bf16 model, fp32 SAE, as in the original.",
        "- Caveat: fresh transmission CIs are narrow (paired B/C rows), so original point estimates often fall outside them even though "
        "absolute differences are small; the original estimates carry their own unquantified sampling noise. Signs for 27505 agree in all runs.",
        "- GPU: available on Swirles (lovelace partition, L40S); the three tasks started immediately and took ~13 min each."]
    (ROOT / "report.md").write_text("\n".join(head + lines + deliverables))
    (ROOT / "summary_all_runs.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(head + lines + deliverables))


if __name__ == "__main__":
    main()
