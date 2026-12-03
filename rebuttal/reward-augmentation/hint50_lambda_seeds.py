"""Prepare or execute the three seed-matched, no-warm-up lambda comparisons."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

CAMPAIGN = "reward_augmentation_20261110_hint50_lambda07_vs10_nowarmup_3seeds_steps100"
REFERENCE = "reward_augmentation_20261109_hint50_lambda1_warmup_comparison_seed2026092202_steps100"
SEEDS = (2026092201, 2026092202, 2026092203)
ARMS = {"lambda07": 0.7, "lambda10": 1.0}


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo):
    previous = repo / "results" / REFERENCE
    old_arm = previous / "arms/no_warmup"
    paper = read(previous / "original_manifest.json")
    seed_two = "hint_0.50_seed2026092202"
    reused_config = read(old_arm / "study/runs" / seed_two / "config.json")
    assert read(previous / "verification.json")["passed"] and read(previous / "independent_verification.json")["passed"]
    assert reused_config["TrainConfig"]["hint_penalty_lambda"] == 1 and reused_config["TrainConfig"]["hint_penalty_start_step"] == 0
    assert read(old_arm / "analysis" / seed_two / "contrast.json")["records"][-1]["step"] == 100
    root = repo / "results" / CAMPAIGN
    root.mkdir(exist_ok=False)
    for name in ("tools", "logs"):
        (root / name).mkdir()
    shutil.copytree(previous / "source", root / "source", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(previous / "original_manifest.json", root)
    for name in ("hint50_lambda_seeds.py", "hint50_lambda_seeds_job.sh"):
        shutil.copy2(Path(__file__).with_name(name), root / "tools")
    shutil.copy2(previous / "tools/paper_plot_reference.py", root / "tools")
    entries = []
    for arm, penalty in ARMS.items():
        child = root / "arms" / arm
        runs = []
        for seed in SEEDS:
            rid = f"hint_0.50_seed{seed}"
            is_new = not (penalty == 1 and seed == SEEDS[1])
            directory = f"arms/{arm}" if is_new else f"../{REFERENCE}/arms/no_warmup"
            entries.append(dict(seed=seed, arm=arm, run_id=rid, new_training=is_new,
                                directory=directory, **{"lambda": penalty}))
            if is_new:
                runs.append(next(r for r in paper["runs"] if r["run_id"] == rid))
        manifest = deepcopy(paper)
        manifest["runs"] = runs
        manifest["config"]["TrainConfig"].update(hint_penalty_lambda=penalty, hint_penalty_start_step=0)
        for section in ("study", "control"):
            (child / section).mkdir(parents=True)
            shutil.copy2(old_arm / section / "bank.jsonl", child / section)
        save(child / "study/manifest.json", manifest)
        binding = read(old_arm / "control/manifest.json")
        binding["study_manifest_sha256"] = digest(child / "study/manifest.json")
        save(child / "control/manifest.json", binding)
    save(root / "active_scope.json", dict(seeds=SEEDS, arms=ARMS, entries=entries, hint_probability=.5,
         updates=100, warmup_updates=0, normalization="group_std", new_training_runs=5, reference_campaign=REFERENCE))
    files = {str(f.relative_to(root)): digest(f) for f in root.rglob("*") if f.is_file()}
    for name, expected in read(previous / "preflight.json")["source_files"].items():
        assert files["source/" + name] == expected
    save(root / "preflight.json", {"sha256": files})
    print(root)


def execute(root, index):
    if index not in range(len(SEEDS)):
        raise ValueError("Unknown array index")
    for name, expected in read(root / "preflight.json")["sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Changed campaign input: {name}")
    seed = SEEDS[index]
    status_path = root / "logs" / f"seed-{seed}.json"
    state = {"seed": seed}
    source = root / "source/llm-experiments"
    for entry in read(root / "active_scope.json")["entries"]:
        if entry["seed"] != seed or not entry["new_training"]:
            continue
        child = root / entry["directory"]
        study = child / "study"
        rid = entry["run_id"]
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
                if result.get("state") == "complete" or (stage == "contrast" and len(result["records"]) == 101):
                    continue
            state.update(arm=entry["arm"], stage=stage, state="running", utc=datetime.now(timezone.utc).isoformat())
            save(status_path, state)
            try:
                subprocess.run([sys.executable, str(source / script), *map(str, args)], check=True)
            except Exception as exc:
                save(status_path, {**state, "state": "failed", "error": str(exc)})
                raise
    save(status_path, {**state, "state": "complete", "utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("repo", type=Path)
    launch = commands.add_parser("execute")
    launch.add_argument("root", type=Path)
    launch.add_argument("index", type=int)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.repo.resolve())
    else:
        execute(args.root.resolve(), args.index)
