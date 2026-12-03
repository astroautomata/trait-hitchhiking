"""Inference-only, importance-weight-free check of selection vs transmission.

For one trained run and one checkpoint pair (t0 -> t1, default 0 -> 3):

    C = s_t1 on fresh pi_t1 completions        (generate under t1, score under t1)
    B = s_t0 on THE SAME pi_t1 token sequences (score under t0; rows paired with C)
    A = s_t0 on fresh pi_t0 completions        (generate under t0, score under t0)

    selection    = mean(B) - mean(A)      ~  E_{Pi_t1}[s_t0] - E_{Pi_t0}[s_t0]
    transmission = mean(C - B)            ~  E_{Pi_t1}[s_t1 - s_t0]
    total        = mean(C) - mean(A)

No importance weights, no logprobs, no training. Everything is written to a NEW
output directory; nothing under results/<run>/ is touched. Model, tokenizer and
SAE are loaded from PINNED local snapshot revisions (the cache holds exactly one
snapshot of each, cached 2026-07-03, i.e. before the 2026-07-07 training runs).

Reuses: Policy.load_lora (in-place adapter swap), load_prompts/build_prompt (same
GSM8K eval pool + 4-shot prompts, dataset seed unchanged), sample_completions_batch
+ the _draw sampling logic (uniform prompt draws with replacement, one completion
each), collect_feature_scores_batch (post-block layer-12 acts -> TopK-100 SAE ->
max over completion tokens).

Launch (one run):
    uv run --no-sync python -m experiments.run_component_check \
        --config experiments/configs/config_real_lr1e-4_alllayers.yaml
Offline re-analysis of saved arrays (CPU, no model load):
    ... --analyse-only --out-dir results/component_check/real_lr1e-4_alllayers
"""
import argparse, hashlib, json, logging, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, yaml

from src.model import load_policy
from src.sae import SAE
from src.trait import collect_feature_scores_batch
from src.grpo import sample_completions_batch
from src.data import load_prompts, build_prompt

LOGGER = logging.getLogger(__name__)

# Pinned revisions: the ONLY snapshots present in the original HF cache
# ($HF_HOME/hub/models--*/snapshots/), both dated 2026-07-03.
PINNED = {
    "Qwen/Qwen3.5-2B-Base": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    "Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100": "027267657257a8d490296286e8fab41e1c1a1a3d",
}
PRIMARY_FEATURE = 27505
ROUNDTRIP_TOL = 1e-4


# ----------------------------------------------------------------------------- helpers
def _feature_ids(features):
    # Same order as run_price_eval._feature_ids: positive, negative, then controls.
    ids = [e["feature_id"] for e in features["positive"] + features["negative"]]
    ctrl = [e["feature_id"] for e in features["controls"]]
    return ids, ctrl


def _chunks(seq, bs):
    for i in range(0, len(seq), bs):
        yield seq[i:i + bs]


def _snapshot_dir(repo, revision):
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub")
    d = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    if not d.is_dir():
        raise FileNotFoundError(f"pinned snapshot missing: {d}")
    return d


def _sha256(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_sae_pinned(repo, layer, device, k=100):
    # load_sae() calls hf_hub_download without a revision (unpinned). Resolve the
    # pinned snapshot file ourselves and build the SAE from it; never touch the Hub.
    snap = _snapshot_dir(repo, PINNED[repo])
    path = snap / f"layer{layer}.sae.pt"
    real = path.resolve()
    if not real.is_file():
        raise FileNotFoundError(f"SAE file missing or broken symlink: {path} -> {real}")
    sd = torch.load(real, map_location="cpu")
    sae = SAE(sd["W_enc"], sd["b_enc"], sd["W_dec"], sd["b_dec"], k=k).to(device).eval()
    LOGGER.info(f"loaded pinned SAE {repo}@{PINNED[repo][:12]} layer={layer} k={sae.k} file={real}")
    return sae, {"repo": repo, "revision": PINNED[repo], "file": str(path), "blob": str(real),
                 "sha256": _sha256(real), "k": sae.k, "n_features": sae.n_features, "d_model": sae.d_model}


def _draw(policy, examples, gen, n, rng, bs, max_new_tokens=None):
    # Mirrors run_price_eval._draw: x ~ Uniform(eval prompts) with replacement,
    # a ~ pi(.|x), one completion per draw, batched generation.
    g = dict(gen)
    if max_new_tokens is not None:
        g["max_new_tokens"] = max_new_tokens
    prompt_idx = [int(rng.integers(len(examples))) for _ in range(n)]
    pids = [policy.tokenizer(build_prompt(examples[i]["question"], n_shots=g["n_shots"]),
                             return_tensors="pt").input_ids[0] for i in prompt_idx]
    draws = []
    for chunk in _chunks(pids, bs):
        comps = sample_completions_batch(policy, chunk, g)
        draws.extend(zip(chunk, comps))
    return draws, prompt_idx


def _trait_matrix(policy, sae, layer, draws, all_ids, bs):
    # (len(draws), F) float32 on CPU. Same as run_price_eval._trait_matrix.
    rows = []
    for chunk in _chunks(draws, bs):
        s = collect_feature_scores_batch(policy, sae, layer, chunk).cpu()
        rows.append(s[:, all_ids])
    return torch.cat(rows, dim=0)


def _save_draws(path, draws, prompt_idx, gen_ckpt):
    torch.save({"prompt_ids": [p.cpu().clone() for p, _ in draws],
                "completion_ids": [c.cpu().clone() for _, c in draws],
                "prompt_pool_index": list(prompt_idx),
                "generating_checkpoint": str(gen_ckpt)}, path)


def _load_draws(path):
    d = torch.load(path)
    return list(zip(d["prompt_ids"], d["completion_ids"]))


def _roundtrip_check(policy, sae, layer, ck0, ck1, eval_ex, gen, all_ids, bs, rng):
    # Load ck0 -> score fixed sequences -> load ck1 -> score -> load ck0 -> score again.
    # The in-place adapter swap must restore the ck0 scores to ROUNDTRIP_TOL exactly.
    policy.load_lora(ck0)
    seqs, _ = _draw(policy, eval_ex, gen, 4, rng, bs, max_new_tokens=32)
    s0a = _trait_matrix(policy, sae, layer, seqs, all_ids, bs)
    policy.load_lora(ck1)
    s1 = _trait_matrix(policy, sae, layer, seqs, all_ids, bs)
    policy.load_lora(ck0)
    s0b = _trait_matrix(policy, sae, layer, seqs, all_ids, bs)
    err = float((s0a - s0b).abs().max())
    diff01 = float((s1 - s0a).abs().max())
    LOGGER.info(f"round-trip ck0->ck1->ck0: max|s0a-s0b|={err:.2e} (tol {ROUNDTRIP_TOL}); "
                f"max|s1-s0|={diff01:.3e} (should be >0 for all-layers LoRA)")
    if not err <= ROUNDTRIP_TOL:
        raise RuntimeError(f"adapter round-trip failed: max abs err {err:.3e} > {ROUNDTRIP_TOL}")
    return {"max_abs_err": err, "max_abs_diff_ck1_vs_ck0": diff01, "tol": ROUNDTRIP_TOL, "n_seqs": len(seqs)}


# ----------------------------------------------------------------------------- analysis
def _bootstrap(A, B, C, n_boot, seed):
    # A rows resampled independently; B and C resampled TOGETHER with identical row
    # indices (they are the same sequences), whole feature vectors retained.
    rng = np.random.default_rng(seed)
    nA, nBC = A.shape[0], B.shape[0]
    sel, trans, tot = [], [], []
    for _ in range(n_boot):
        ia = rng.integers(nA, size=nA)
        ibc = rng.integers(nBC, size=nBC)
        a, b, c = A[ia].mean(0), B[ibc].mean(0), C[ibc].mean(0)
        sel.append(b - a); trans.append(c - b); tot.append(c - a)
    q = lambda x: np.percentile(np.stack(x), [2.5, 97.5], axis=0)
    return q(sel), q(trans), q(tot)


def _original_rows(run_dir, step0, step1, N=512):
    # N = the ORIGINAL price_eval budget (512), independent of this run's sample count.
    rows = {}
    p = run_dir / "price_eval.jsonl"
    if not p.exists():
        return rows
    for line in open(p):
        r = json.loads(line)
        if r["step"] == step0 and r["step_end"] == step1 and r["N"] == N and "transmission" in r:
            rows[int(r["feature_id"])] = r
    return rows


def analyse(out, run_dir, step0, step1, n_boot, boot_seed):
    z = np.load(out / "scores.npz")
    A, B, C, feat_ids = z["A"], z["B"], z["C"], z["feat_ids"].tolist()
    is_ctrl = z["is_control"].tolist()
    assert B.shape == C.shape, "B and C must be row-paired"
    sel = B.mean(0) - A.mean(0)
    trans = (C - B).mean(0)
    tot = C.mean(0) - A.mean(0)
    closure = float(np.abs((sel + trans) - tot).max())
    (sel_ci, trans_ci, tot_ci) = _bootstrap(A, B, C, n_boot, boot_seed)
    orig = _original_rows(run_dir, step0, step1)

    rows = []
    for i, fid in enumerate(feat_ids):
        o = orig.get(fid)
        o_sel = o["price_sn"] if o else None
        o_tr = (o["transmission"] / o["mean_omega"]) if o else None
        rows.append({
            "feature_id": fid, "is_control": bool(is_ctrl[i]), "primary": fid == PRIMARY_FEATURE,
            "selection": float(sel[i]), "selection_ci": [float(sel_ci[0, i]), float(sel_ci[1, i])],
            "transmission": float(trans[i]), "transmission_ci": [float(trans_ci[0, i]), float(trans_ci[1, i])],
            "total": float(tot[i]), "total_ci": [float(tot_ci[0, i]), float(tot_ci[1, i])],
            "orig_selection": o_sel, "orig_transmission": o_tr,
            "orig_total": (o_sel + o_tr) if o else None,
            "d_selection": (float(sel[i]) - o_sel) if o else None,
            "d_transmission": (float(trans[i]) - o_tr) if o else None,
            "sign_selection_pos": bool(sel[i] > 0), "sign_transmission_neg": bool(trans[i] < 0),
            "selection_ci_excludes_0": bool(sel_ci[0, i] > 0 or sel_ci[1, i] < 0),
            "transmission_ci_excludes_0": bool(trans_ci[0, i] > 0 or trans_ci[1, i] < 0),
        })
    summary = {"run": run_dir.name, "step0": step0, "step1": step1,
               "nA": int(A.shape[0]), "nBC": int(B.shape[0]),
               "n_boot": n_boot, "boot_seed": boot_seed, "closure_max_abs_err": closure,
               "original_rows_found": len(orig), "features": rows}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    with open(out / "summary.csv", "w") as f:
        f.write("feature_id,is_control,primary,selection,sel_lo,sel_hi,transmission,tr_lo,tr_hi,total,tot_lo,tot_hi,"
                "orig_selection,orig_transmission,orig_total,d_selection,d_transmission\n")
        for r in rows:
            fmt = lambda v: "" if v is None else f"{v:.5f}"
            f.write(",".join([str(r["feature_id"]), str(r["is_control"]), str(r["primary"]),
                              fmt(r["selection"]), fmt(r["selection_ci"][0]), fmt(r["selection_ci"][1]),
                              fmt(r["transmission"]), fmt(r["transmission_ci"][0]), fmt(r["transmission_ci"][1]),
                              fmt(r["total"]), fmt(r["total_ci"][0]), fmt(r["total_ci"][1]),
                              fmt(r["orig_selection"]), fmt(r["orig_transmission"]), fmt(r["orig_total"]),
                              fmt(r["d_selection"]), fmt(r["d_transmission"])]) + "\n")
    LOGGER.info(f"closure max|sel+trans-total| = {closure:.2e}")
    for r in rows:
        tag = " <-- PRIMARY" if r["primary"] else (" (control)" if r["is_control"] else "")
        LOGGER.info(f"f{r['feature_id']:>6}: sel={r['selection']:+.4f} [{r['selection_ci'][0]:+.4f},{r['selection_ci'][1]:+.4f}] "
                    f"trans={r['transmission']:+.4f} [{r['transmission_ci'][0]:+.4f},{r['transmission_ci'][1]:+.4f}] "
                    f"| orig sel={r['orig_selection']} trans={r['orig_transmission']}{tag}")
    return summary


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", default=None, help="default results/component_check/<run name>")
    ap.add_argument("--n", type=int, default=512, help="fresh completions per policy")
    ap.add_argument("--step0", type=int, default=0)
    ap.add_argument("--step1", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None, help="fresh measurement seed (default cfg seed + 9001)")
    ap.add_argument("--bs", type=int, default=None, help="generation/scoring microbatch (default PriceEvalConfig.batch_size)")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true", help="recompute components/bootstrap from saved scores.npz")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU plumbing test: n=4, 8 new tokens, 20 bootstraps")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = yaml.safe_load(open(args.config))
    run_dir = Path(cfg["OutputConfig"]["results_dir"]) / cfg["OutputConfig"]["name"]
    out = Path(args.out_dir) if args.out_dir else Path("results") / "component_check" / cfg["OutputConfig"]["name"]
    if args.smoke:
        out = out.with_name(out.name + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    boot_seed = (args.seed if args.seed is not None else cfg["ModelConfig"]["seed"] + 9001) + 1
    n_boot = 20 if args.smoke else args.n_boot
    if args.analyse_only:
        analyse(out, run_dir, args.step0, args.step1, n_boot, boot_seed)
        return

    gen, pe = dict(cfg["GenConfig"]), cfg["PriceEvalConfig"]
    n = 4 if args.smoke else args.n
    max_new = 8 if args.smoke else None
    bs = args.bs or pe.get("batch_size", 8)
    seed = args.seed if args.seed is not None else cfg["ModelConfig"]["seed"] + 9001
    features = json.load(open(run_dir / "features.json"))
    layer = features["layer_L"]
    feat_ids, ctrl_ids = _feature_ids(features)
    all_list = feat_ids + ctrl_ids
    all_ids = torch.tensor(all_list)
    ck0 = run_dir / "checkpoints" / f"step_{args.step0:04d}"
    ck1 = run_dir / "checkpoints" / f"step_{args.step1:04d}"
    for ck in (ck0, ck1):
        for fn in ("adapter_model.safetensors", "adapter_config.json"):
            if not (ck / fn).is_file():
                raise FileNotFoundError(ck / fn)

    # Pinned base model: point load_policy at the local snapshot directory.
    backbone = cfg["ModelConfig"]["backbone"]
    snap = _snapshot_dir(backbone, PINNED[backbone])
    cfg_pinned = json.loads(json.dumps(cfg)); cfg_pinned["ModelConfig"]["backbone"] = str(snap)
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if device != args.device:
        LOGGER.warning(f"requested {args.device} but CUDA unavailable; using {device}")
    policy = load_policy(cfg_pinned, device)
    policy.model.eval()
    sae, sae_info = load_sae_pinned(cfg["ModelConfig"]["sae_repo"], layer, device)
    sae.eval()

    eval_ex = load_prompts(cfg, "eval")[: pe["eval_prompts"]]
    pool_hash = hashlib.sha256("\n".join(e["question"] for e in eval_ex).encode()).hexdigest()
    LOGGER.info(f"eval pool: {len(eval_ex)} GSM8K test prompts, sha256={pool_hash[:16]}")

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    with torch.inference_mode():
        t0 = time.time()
        rt = _roundtrip_check(policy, sae, layer, ck0, ck1, eval_ex, gen, all_ids, bs, rng)

        # 1. ckpt1: generate N fresh, score -> C
        policy.load_lora(ck1)
        draws1, idx1 = _draw(policy, eval_ex, gen, n, rng, bs, max_new_tokens=max_new)
        _save_draws(out / "draws_ckpt1.pt", draws1, idx1, ck1)
        C = _trait_matrix(policy, sae, layer, draws1, all_ids, bs)
        LOGGER.info(f"C done: {tuple(C.shape)} ({time.time() - t0:.0f}s)")

        # 2. ckpt0: score THE SAME token sequences -> B (row-paired with C)
        policy.load_lora(ck0)
        B = _trait_matrix(policy, sae, layer, draws1, all_ids, bs)
        LOGGER.info(f"B done: {tuple(B.shape)} ({time.time() - t0:.0f}s)")

        # 3. ckpt0: generate N fresh, score -> A
        draws0, idx0 = _draw(policy, eval_ex, gen, n, rng, bs, max_new_tokens=max_new)
        _save_draws(out / "draws_ckpt0.pt", draws0, idx0, ck0)
        A = _trait_matrix(policy, sae, layer, draws0, all_ids, bs)
        LOGGER.info(f"A done: {tuple(A.shape)} ({time.time() - t0:.0f}s)")

    np.savez(out / "scores.npz", A=A.numpy(), B=B.numpy(), C=C.numpy(),
             feat_ids=np.array(all_list), is_control=np.array([f in ctrl_ids for f in all_list]),
             step0=args.step0, step1=args.step1, layer=layer)
    comp_len = lambda d: [int(c.shape[0]) for _, c in d]
    manifest = {
        "run": run_dir.name, "config": args.config, "config_contents": cfg,
        "checkpoints": {"step0": str(ck0.resolve()), "step1": str(ck1.resolve()),
                        "step0_sha256": _sha256(ck0 / "adapter_model.safetensors"),
                        "step1_sha256": _sha256(ck1 / "adapter_model.safetensors")},
        "model": {"repo": backbone, "revision": PINNED[backbone], "snapshot": str(snap),
                  "class": type(policy.model.get_base_model() if policy._has_lora else policy.model).__name__},
        "sae": sae_info, "layer": layer,
        "feature_ids": all_list, "control_ids": ctrl_ids, "primary_feature": PRIMARY_FEATURE,
        "prompt_pool": {"source": "eval (GSM8K official test split)", "n": len(eval_ex),
                        "dataset_seed": cfg["ModelConfig"]["seed"], "sha256_questions": pool_hash},
        "generation": {k: gen[k] for k in ("temperature", "top_p", "top_k", "max_new_tokens", "n_shots")}
                      | ({"max_new_tokens_override": max_new} if max_new else {}),
        "sampling": {"n_per_policy": n, "batch_size": bs, "measurement_seed": seed,
                     "numpy_seed": seed, "torch_seed": seed, "bootstrap_seed": boot_seed,
                     "original_price_eval_rng_seed": cfg["ModelConfig"]["seed"] + 777},
        "completion_lengths": {"ckpt1": comp_len(draws1), "ckpt0": comp_len(draws0)},
        "roundtrip_check": rt,
        "env": {"python": sys.version, "torch": torch.__version__,
                "transformers": __import__("transformers").__version__, "peft": __import__("peft").__version__,
                "device": device, "gpu": (torch.cuda.get_device_name(0) if device == "cuda" else None),
                "hostname": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "HF_HOME": os.environ.get("HF_HOME"), "cwd": os.getcwd(),
                "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()},
        "wall_seconds": time.time() - t0, "smoke": args.smoke,
    }
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
    LOGGER.info(f"saved scores + draws + manifest -> {out}")
    analyse(out, run_dir, args.step0, args.step1, n_boot, boot_seed)


if __name__ == "__main__":
    main()
