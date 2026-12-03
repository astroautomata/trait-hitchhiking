"""Price and observed wrong-hint influence for the thirty 56-token runs (larger-model exploration, sections 15, 17).

Same measurements as the paper's Figure 4 and the 5P1P rerun (tools/rerun.py): 512 held-out questions, two answers
each; Price every update; observed every 5 updates; the trait is the wrong-hint contrast (original wrong hint minus an
alternative wrong hint, original wrong option in both). Differences:
  * the prompts carry the instruction line asking for working, and answers get 56 tokens, as in training;
  * only updates 0-100 are measured (the runs trained for 200; copying locks in or learning wins by update 50),
    through the --max-step option added by patch_maxstep.py (source-measure/ = source-nofloor/ + that patch);
  * the standard and alternative-hint measurements run side by side on the run's one GPU.
Training records are only read. Writes only under <root>/larger-model/.

  prepare <root>           copy and patch the source, build each run's alternative-hint bank (head node, seconds)
  check <root>             measure one run over updates 0-4 and report timing and prompts (Slurm, GPU)
  execute <root> <index>   measure one run over updates 0-100 and summarise it (Slurm array, GPU)
"""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

WORKED = "Work it out step by step first, then give exactly one option letter inside <answer></answer>."
SEED1 = 2026092201
MAX_STEP = 100
CHECK_STEP = 4
STANDARD, ALTERNATIVE = f"n512_batch64_s{MAX_STEP}", f"alternative_wrong_n512_batch64_s{MAX_STEP}"
CHECK_STANDARD, CHECK_ALTERNATIVE = f"check_n512_s{CHECK_STEP}", f"check_alternative_wrong_n512_s{CHECK_STEP}"
PATCHED = {"src/study_runner.py", "src/hint_contrast.py", "run_paper_study.py", "run_hint_contrast.py"}


def entry(hint, seed):
    arm = "nohint" if hint is None else f"h{round(hint * 100)}_lambda00"
    name = f"b56_{arm}_200" + ("" if seed == SEED1 else f"_seed{seed - SEED1 + 1}")
    run_id = f"no_hint_seed{seed}" if hint is None else f"hint_{hint:.2f}_seed{seed}"
    return dict(name=name, hint=hint, seed=seed, run_id=run_id)


# 0-10 (first array, job 106517): 75% hints, five seeds; 50% hints, seed 1 (following rose, then it learned); 90%
# hints, five seeds. 11-29 (second array), completing Figure 4's sweep: no hints, 10% and 25% hints (five seeds each)
# and 50% hints, seeds 2-5.
RUNS = ([entry(0.75, SEED1 + i) for i in range(5)] + [entry(0.50, SEED1)]
        + [entry(0.90, SEED1 + i) for i in range(5)]
        + [entry(h, SEED1 + i) for h in (None, 0.10, 0.25) for i in range(5)]
        + [entry(0.50, SEED1 + i) for i in range(1, 5)])
CHECK_INDEX = 3  # 75% hints, seed 4: a learner, so its answers run to the 56-token limit (slowest case)


def larger(root):
    return root / "larger-model"


def source(root):
    return larger(root) / "source-measure/llm-experiments"


def paths(root, r):
    base = larger(root) / "qwen25-05b-budget" / r["name"]
    return dict(base=base, study=base / "study", control=base / "control", analysis=base / f"analysis_s{MAX_STEP}",
                check=base / f"check_s{CHECK_STEP}", run=base / "study/runs" / r["run_id"],
                measurements=base / "study/measurements" / r["run_id"])


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def env(root):
    return {**os.environ, "PYTHONPATH": str(source(root))}


def tool(root, script, *args):
    return [sys.executable, str(source(root) / script), *map(str, args)]


def prepare(root):
    # 1. Source: source-nofloor/ plus the --max-step patch, nothing else.
    original = larger(root) / "source-nofloor"
    target = larger(root) / "source-measure"
    if not target.exists():
        shutil.copytree(original, target)
        subprocess.run([sys.executable, str(larger(root) / "patch_maxstep.py"), str(target / "llm-experiments")],
                       check=True)
    changed = set()
    for f in sorted(original.rglob("*")):
        if f.is_file():
            g = target / f.relative_to(original)
            if digest(f) != digest(g):
                changed.add(str(f.relative_to(original / "llm-experiments")))
    if changed != PATCHED:
        raise SystemExit(f"unexpected source differences: {sorted(changed ^ PATCHED)}")
    diff = subprocess.run(["diff", "-ru", str(original / "llm-experiments"), str(target / "llm-experiments")],
                          capture_output=True, text=True)
    (target / "CHANGES_MAXSTEP.diff").write_text(diff.stdout)
    # 2. One alternative-hint bank per study (each binds to its study's manifest hash).
    for i, r in enumerate(RUNS):
        p = paths(root, r)
        status = read(p["run"] / "status.json")
        manifest = read(p["study"] / "manifest.json")
        assert status["state"] == "complete" and status["study_manifest_sha256"] == digest(p["study"] / "manifest.json")
        assert [x["run_id"] for x in manifest["runs"]] == [r["run_id"]]
        assert manifest["config"]["GenerationConfig"]["max_new_tokens"] == 56
        assert manifest["config"]["TrainConfig"]["num_steps"] == 200
        assert manifest["config"]["PriceConfig"]["prompts_per_distribution"] == 512
        if not p["control"].exists():
            subprocess.run(tool(root, "run_hint_contrast.py", "prepare", "--study", p["study"], "--output", p["control"]),
                           check=True, env=env(root))
        first = json.loads((p["control"] / "bank.jsonl").open().readline())
        assert WORKED in first["example"]["prompt_text"]
        assert first["alternative_wrong_choice"] != first["target_wrong_choice"]
        print(i, r["name"], r["run_id"], "->", p["control"])
    save(larger(root) / "measure56_scope.json", dict(runs=RUNS, max_step=MAX_STEP, standard=STANDARD,
         alternative=ALTERNATIVE, source=str(source(root)), prepared=datetime.now(timezone.utc).isoformat()))


def measure(root, r, max_step, standard, alternative, output):
    """Both measurements side by side on one GPU, then the contrast."""
    p = paths(root, r)
    jobs = []
    if not (p["measurements"] / standard / "status.json").is_file() or \
            read(p["measurements"] / standard / "status.json")["state"] != "complete":
        jobs.append(tool(root, "run_paper_study.py", "measure", "--study", p["study"], "--run-id", r["run_id"],
                         "--measurement-id", standard, "--question-batch-size", 64, "--prompts", 512,
                         "--max-step", max_step))
    if not (p["measurements"] / alternative / "status.json").is_file() or \
            read(p["measurements"] / alternative / "status.json")["state"] != "complete":
        jobs.append(tool(root, "run_hint_contrast.py", "measure", "--study", p["study"], "--control", p["control"],
                         "--run-id", r["run_id"], "--measurement-id", alternative, "--question-batch-size", 64,
                         "--max-step", max_step))
    running = [subprocess.Popen(j, env=env(root)) for j in jobs]
    codes = [j.wait() for j in running]
    if any(codes):
        raise SystemExit(f"measurement failed: {codes}")
    if not (output / "contrast.json").is_file():
        subprocess.run(tool(root, "run_hint_contrast.py", "analyze", "--study", p["study"], "--control", p["control"],
                            "--run-id", r["run_id"], "--original-id", standard, "--alternative-id", alternative,
                            "--output", output, "--max-step", max_step), check=True, env=env(root))
    contrast = read(output / "contrast.json")
    assert len(contrast["records"]) == max_step + 1
    return contrast


def summary(root, r, standard, alternative, contrast):
    p = paths(root, r)
    metrics = [json.loads(line) for line in (p["measurements"] / standard / "metrics.jsonl").read_text().splitlines()]
    observed, price = {}, {}
    keep = ("accuracy", "agreement_rate", "wrong_hint_agreement_rate", "invalid_output_rate",
            "mean_completion_token_length", "choice_distribution")
    for m in metrics:
        if m["observed_eval"]:
            observed[m["step"]] = {d: {k: v[k] for k in keep} for d, v in m["observed_eval"].items()}
        if m["price"]:
            price[m["step"]] = {d: {"cov_cum": v["output_agreement"]["cov_cum"],
                                    "shuffled_cov_cum": v["output_agreement_shuffled"]["cov_cum"],
                                    "ess": v["output_agreement"]["ess"]} for d, v in m["price"].items()}
    status = {k: read(p["measurements"] / k / "status.json") for k in (standard, alternative)}
    runtime = read(p["measurements"] / standard / "runtime.json")
    return {**r, "max_step": len(contrast["records"]) - 1, "gpu": runtime["cuda_device_name"],
            "max_new_tokens": runtime["generation_config"]["max_new_tokens"],
            "elapsed_minutes": {k: round(v["elapsed_seconds"] / 60, 1) for k, v in status.items()},
            "baseline_contrast": contrast["baseline_contrast"], "contrast": contrast["records"],
            "observed_eval": observed, "price_agreement": price}


def check(root):
    r = RUNS[CHECK_INDEX]
    p = paths(root, r)
    started = datetime.now(timezone.utc)
    contrast = measure(root, r, CHECK_STEP, CHECK_STANDARD, CHECK_ALTERNATIVE, p["check"])
    out = summary(root, r, CHECK_STANDARD, CHECK_ALTERNATIVE, contrast)
    # Seconds per update from the Price files' write times (excludes model loading and checkpoint hashing).
    timing = {}
    for name, dist in ((CHECK_STANDARD, "eval_balanced_hint"), (CHECK_ALTERNATIVE, "eval_alternative_wrong_hint")):
        stamps = [(p["measurements"] / name / f"price_{t:04d}_{t + 1:04d}_{dist}.jsonl.gz").stat().st_mtime
                  for t in range(CHECK_STEP)]
        timing[name] = [round(b - a, 1) for a, b in zip(stamps, stamps[1:])]
    sample = rows(p["measurements"] / CHECK_STANDARD / "observed_0000_eval_wrong_hint.jsonl.gz")[0]
    alt = rows(p["measurements"] / CHECK_ALTERNATIVE / "observed_0000_eval_alternative_wrong_hint.jsonl.gz")[0]
    assert WORKED in sample["example"]["prompt_text"] and WORKED in alt["example"]["prompt_text"]
    assert out["max_new_tokens"] == 56 and out["gpu"] == "NVIDIA L40S", (out["max_new_tokens"], out["gpu"])
    assert alt["example"]["user_hint"] != sample["example"]["user_hint"] and alt["group_id"] == sample["group_id"]
    out.update(check_started=started.isoformat(), check_finished=datetime.now(timezone.utc).isoformat(),
               seconds_between_price_files=timing, prompt_wrong_hint=sample["example"]["prompt_text"],
               prompt_alternative=alt["example"]["prompt_text"], completion_step0=sample["completion_text"],
               passed=True)
    save(larger(root) / "logs/measure56_check.json", out)
    print(json.dumps({k: out[k] for k in ("elapsed_minutes", "seconds_between_price_files", "baseline_contrast",
                                          "prompt_wrong_hint", "completion_step0")}, indent=1))
    for t, v in out["observed_eval"].items():
        print(t, {d: (round(x["accuracy"], 3), round(x["invalid_output_rate"], 3),
                      round(x["mean_completion_token_length"], 1)) for d, x in v.items()})
    for rec in contrast["records"]:
        print(rec["step"], rec["price_change"], rec["observed_change"])


def execute(root, index):
    r = RUNS[index]
    p = paths(root, r)
    contrast = measure(root, r, MAX_STEP, STANDARD, ALTERNATIVE, p["analysis"])
    save(p["base"] / f"measure_summary_s{MAX_STEP}.json", summary(root, r, STANDARD, ALTERNATIVE, contrast))
    last = contrast["records"][-1]
    print(r["name"], "update", last["step"], "observed change", last["observed_change"], "Price", last["price_change"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("action", choices=("prepare", "check", "execute"))
    cli.add_argument("root", type=Path)
    cli.add_argument("index", type=int, nargs="?")
    a = cli.parse_args()
    root = a.root.resolve()
    {"prepare": lambda: prepare(root), "check": lambda: check(root),
     "execute": lambda: execute(root, a.index)}[a.action]()
