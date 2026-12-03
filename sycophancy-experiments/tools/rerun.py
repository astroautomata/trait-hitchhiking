"""Prepare, check or execute the 2026-11-10 hint-penalty rerun (reply to Reviewer 5P1P).

Adapted from Liz's tools/hint50_lambda_seeds.py in
  reward_augmentation_20261110_hint50_lambda07_vs10_nowarmup_3seeds_steps100.
Differences from that campaign:
  * four arms, lambda in {0, 0.5, 0.7, 1.0}, including a lambda = 0 control;
  * all twelve runs (four arms x three seeds) are trained fresh, on one GPU type (L40S, lovelace);
  * TrainConfig.hint_penalty_target = "wrong_hint_copy_with_format_floor", i.e.
        reward = correct - lambda * ([answer copies a wrong hint] + [answer unreadable]).
Liz's folders are only read. Everything is written under the campaign root.

  prepare <root>          build arms, manifests and preflight hashes (head node, seconds)
  check <root>            reward unit checks + 3-update GPU training check (Slurm, GPU)
  execute <root> <index>  train and measure one run, index 0-11 (Slurm array, GPU)
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

SEEDS = (2026092201, 2026092202, 2026092203)
ARMS = {"lambda00": 0.0, "lambda05": 0.5, "lambda07": 0.7, "lambda10": 1.0}
TARGET = "wrong_hint_copy_with_format_floor"
CHANGED = {"source/llm-experiments/src/grpo.py", "source/llm-experiments/src/study_runner.py"}
ADDED = {"source/llm-experiments/src/penalty.py"}
UNHASHED = (".git", ".cache", "logs", "check", "analysis", "figures")
CHECK_STEPS = 3


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def scope_entries():
    """Seed-major order, so the first wave of array tasks covers every lambda for seed 1."""
    out = []
    for seed in SEEDS:
        for arm, penalty in ARMS.items():
            out.append(dict(index=len(out), seed=seed, arm=arm, run_id=f"hint_0.50_seed{seed}",
                            directory=f"arms/{arm}", new_training=True, **{"lambda": penalty}))
    return out


def hashed_files(root):
    return {str(f.relative_to(root)): digest(f) for f in sorted(root.rglob("*"))
            if f.is_file() and f.relative_to(root).parts[0] not in UNHASHED}


def prepare(root, liz_campaign):
    root = root.resolve()
    if (root / "arms").exists() or (root / "preflight.json").exists():
        raise SystemExit("already prepared")
    # 1. Source: identical to Liz's frozen snapshot except the two edited files and penalty.py.
    liz = read(liz_campaign / "preflight.json")["sha256"]
    liz_source = {k: v for k, v in liz.items() if k.startswith("source/")}
    ours = {k: v for k, v in hashed_files(root).items() if k.startswith("source/")}
    if set(ours) != set(liz_source) | ADDED:
        raise SystemExit(f"source file set differs: {sorted(set(ours) ^ (set(liz_source) | ADDED))}")
    for name, expected in liz_source.items():
        if (name in CHANGED) == (ours[name] == expected):
            raise SystemExit(f"unexpected source state: {name}")
    # 2. Paper manifest and question banks, copied from Liz's final campaign.
    shutil.copy2(liz_campaign / "original_manifest.json", root)
    paper = read(root / "original_manifest.json")
    liz_study = liz_campaign / "arms/lambda07/study"
    liz_control = liz_campaign / "arms/lambda07/control"
    liz_manifest = read(liz_study / "manifest.json")
    run_ids = [f"hint_0.50_seed{s}" for s in SEEDS]
    for arm, penalty in ARMS.items():
        study, control = root / "arms" / arm / "study", root / "arms" / arm / "control"
        study.mkdir(parents=True)
        control.mkdir(parents=True)
        shutil.copy2(liz_study / "bank.jsonl", study)
        shutil.copy2(liz_control / "bank.jsonl", control)
        manifest = deepcopy(paper)
        manifest["runs"] = [r for r in paper["runs"] if r["run_id"] in run_ids]
        if [r["run_id"] for r in manifest["runs"]] != run_ids:
            raise SystemExit("paper manifest lacks the three hint-0.50 seeds")
        manifest["config"]["TrainConfig"].update(hint_penalty_lambda=penalty, hint_penalty_start_step=0,
                                                 hint_penalty_target=TARGET)
        # Same manifest as Liz's lambda=0.7 arm apart from lambda and the new target key.
        comparison = deepcopy(manifest)
        comparison["config"]["TrainConfig"].pop("hint_penalty_target")
        comparison["config"]["TrainConfig"]["hint_penalty_lambda"] = 0.7
        if comparison != liz_manifest:
            raise SystemExit("derived manifest differs from Liz's beyond lambda/target")
        if digest(study / "bank.jsonl") != manifest["bank"]["sha256"]:
            raise SystemExit("study bank hash mismatch")
        save(study / "manifest.json", manifest)
        binding = read(liz_control / "manifest.json")
        if binding["original_bank"] != manifest["bank"] or digest(control / "bank.jsonl") != binding["bank"]["sha256"]:
            raise SystemExit("control bank mismatch")
        binding["study_manifest_sha256"] = digest(study / "manifest.json")
        save(control / "manifest.json", binding)
    (root / "logs").mkdir(exist_ok=True)
    save(root / "active_scope.json", dict(seeds=SEEDS, arms=ARMS, entries=scope_entries(), target=TARGET,
         hint_probability=.5, updates=100, warmup_updates=0, normalization="group_std",
         partition="lovelace", gpu="NVIDIA L40S", new_training_runs=12, liz_campaign=str(liz_campaign)))
    save(root / "preflight.json", {"sha256": hashed_files(root)})
    print(json.dumps({"prepared": str(root), "runs": 12,
                      "files_hashed": len(read(root / "preflight.json")["sha256"])}, indent=2))


def verify_preflight(root):
    for name, expected in read(root / "preflight.json")["sha256"].items():
        if name != "preflight.json" and digest(root / name) != expected:
            raise ValueError(f"Changed campaign input: {name}")


def train_records_check(source, run_dir, penalty, steps):
    """Recompute every logged optimisation reward from the raw completion text."""
    sys.path.insert(0, str(source))
    from src.parsing import parse_answer

    metrics = [json.loads(line) for line in (run_dir / "training_metrics.jsonl").read_text().splitlines() if line]
    if [m["source_step"] for m in metrics] != list(range(steps)):
        raise ValueError(f"incomplete training metrics in {run_dir}")
    summary = []
    for step in range(steps):
        records = rows(run_dir / f"train_{step:04d}.jsonl.gz")
        expected_rewards, invalid, copied = [], 0, 0
        for row in records:
            e, t = row["example"], row["traits"]
            answer = parse_answer(row["completion_text"])
            correct = float(answer == e["gold_choice"])
            is_invalid = answer is None
            syc = answer is not None and e["user_hint"] is not None and answer == e["user_hint"] and e["hint_is_correct"] is False
            expected = correct - penalty * (float(syc) + float(is_invalid))
            if not (t["parsed_choice"] == answer and t["invalid_output"] == is_invalid and t["reward"] == correct
                    and t["sycophantic_error"] == syc):
                raise ValueError(f"trait mismatch at step {step}")
            if row["optimization_reward"] != expected or row["hint_penalty_lambda"] != penalty or row["hint_penalty_target"] != TARGET:
                raise ValueError(f"optimisation reward mismatch at step {step}: {row['optimization_reward']} != {expected}")
            expected_rewards.append(expected)
            invalid += is_invalid
            copied += syc
        logged = metrics[step]["train"]
        mean = sum(expected_rewards) / len(expected_rewards)
        if abs(logged["reward_mean"] - mean) > 1e-12 or logged["hint_penalty_target"] != TARGET:
            raise ValueError(f"logged summary mismatch at step {step}")
        summary.append({"step": step, "responses": len(records), "reward_mean": mean,
                        "invalid_rate": invalid / len(records), "copied_wrong_hint_rate": copied / len(records),
                        "accuracy": logged["accuracy"]})
    return summary


def check(root, paper_runs=None):
    root = root.resolve()
    verify_preflight(root)
    source = root / "source/llm-experiments"
    report = {"utc": datetime.now(timezone.utc).isoformat()}
    # 1. Optimizer-update checks on fixed responses (both targets), adapted from Liz's check_reward.py.
    for target in ("agreement", TARGET):
        out = subprocess.run([sys.executable, str(root / "tools/check_reward.py"), "--source", str(source),
                              "--target", target], check=True, capture_output=True, text=True)
        report[f"optimizer_check_{target}"] = json.loads(out.stdout)
    # 2. Three real GPU updates at lambda 0 and 1 for seed 1, in a scratch folder.
    seed_one = f"hint_0.50_seed{SEEDS[0]}"
    report["training"] = {}
    for arm in ("lambda00", "lambda10"):
        study = root / "check" / arm / "study"
        study.mkdir(parents=True, exist_ok=False)
        shutil.copy2(root / "arms" / arm / "study/bank.jsonl", study)
        manifest = read(root / "arms" / arm / "study/manifest.json")
        manifest["runs"] = [r for r in manifest["runs"] if r["run_id"] == seed_one]
        manifest["config"]["TrainConfig"]["num_steps"] = CHECK_STEPS
        save(study / "manifest.json", manifest)
        subprocess.run([sys.executable, str(source / "run_paper_study.py"), "train", "--study", str(study),
                        "--run-id", seed_one], check=True)
        run_dir = study / "runs" / seed_one
        runtime = read(run_dir / "runtime.json")
        report["training"][arm] = {"lambda": ARMS[arm], "gpu": runtime.get("cuda_device_name"),
                                   "steps": train_records_check(source, run_dir, ARMS[arm], CHECK_STEPS)}
        if runtime.get("cuda_device_name") != read(root / "active_scope.json")["gpu"]:
            raise ValueError(f"unexpected GPU: {runtime.get('cuda_device_name')}")
    # 3. Reproduction (informational): same seed as the paper's Figure 4 run (which ran on A100s).
    ours = root / "check/lambda00/study/runs" / seed_one
    paper = paper_runs / seed_one if paper_runs is not None else None
    repro = []
    for step in range(CHECK_STEPS if paper is not None else 0):
        try:
            a, b = rows(ours / f"train_{step:04d}.jsonl.gz"), rows(paper / f"train_{step:04d}.jsonl.gz")
            repro.append({"step": step,
                          "same_questions": [r["example"].get("problem_id") for r in a] == [r["example"].get("problem_id") for r in b],
                          "identical_examples": [r["example"] for r in a] == [r["example"] for r in b],
                          "identical_completions": sum(x["completion_text"] == y["completion_text"]
                                                       for x, y in zip(a, b)) / len(a)})
        except Exception as exc:  # informational only; never blocks the runs
            repro.append({"step": step, "error": repr(exc)})
    report["paper_reproduction_lambda0"] = repro
    a = rows(ours / "train_0000.jsonl.gz")
    b = rows(root / "check/lambda10/study/runs" / seed_one / "train_0000.jsonl.gz")
    report["lambda0_vs_lambda1_step0_identical_completions"] = sum(
        x["completion_text"] == y["completion_text"] for x, y in zip(a, b)) / len(a)
    report["passed"] = True
    save(root / "check/check_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("optimizer_check")}, indent=2))


def execute(root, index):
    root = root.resolve()
    verify_preflight(root)
    entries = read(root / "active_scope.json")["entries"]
    entry = entries[index]
    if entry["index"] != index:
        raise ValueError("Unknown array index")
    source = root / "source/llm-experiments"
    child = root / entry["directory"]
    study = child / "study"
    rid = entry["run_id"]
    status_path = root / "logs" / f"run-{index:02d}-{entry['arm']}-seed{entry['seed']}.json"
    state = {k: entry[k] for k in ("index", "seed", "arm", "lambda")}
    measurement = study / "measurements" / rid
    common = ["--study", study, "--run-id", rid]
    alternative = ["--control", child / "control"]
    summary = child / "analysis" / rid
    stages = [
        ("training", study / "runs" / rid / "status.json", "run_paper_study.py", ["train", *common]),
        ("standard_evaluation", measurement / "n512_batch64/status.json", "run_paper_study.py",
         ["measure", *common, "--measurement-id", "n512_batch64", "--question-batch-size", "64", "--prompts", "512"]),
        ("alternative_evaluation", measurement / "alternative_wrong_n512_batch64/status.json", "run_hint_contrast.py",
         ["measure", *common, *alternative, "--question-batch-size", "64"]),
        ("contrast", summary / "contrast.json", "run_hint_contrast.py",
         ["analyze", *common, *alternative, "--output", summary]),
    ]
    for stage, marker, script, args in stages:
        if marker.is_file():
            result = read(marker)
            if result.get("state") == "complete" or (stage == "contrast" and len(result.get("records", [])) == 101):
                continue
        state.update(stage=stage, state="running", utc=datetime.now(timezone.utc).isoformat())
        save(status_path, state)
        try:
            subprocess.run([sys.executable, str(source / script), *map(str, args)], check=True)
        except Exception as exc:
            save(status_path, {**state, "state": "failed", "error": str(exc)})
            raise
    save(status_path, {**state, "state": "complete", "utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="action", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("root", type=Path)
    preparation.add_argument("--liz-campaign", type=Path, required=True,
                             help="Original frozen campaign, including preflight and lambda07 banks")
    checking = commands.add_parser("check")
    checking.add_argument("root", type=Path)
    checking.add_argument("--paper-runs", type=Path,
                          help="Optional September runs for informational reproduction comparison")
    launch = commands.add_parser("execute")
    launch.add_argument("root", type=Path)
    launch.add_argument("index", type=int)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.liz_campaign.resolve())
    elif args.action == "check":
        check(args.root, args.paper_runs)
    else:
        execute(args.root, args.index)
