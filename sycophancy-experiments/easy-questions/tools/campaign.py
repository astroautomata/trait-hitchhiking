"""Hint-penalty experiment on questions the model can partly solve (reply to Reviewer 5P1P).

Why: on the paper's 'medium' questions the 0.5B model cannot do the arithmetic, so following the
hint is its only route to reward, and every penalised run of the 2026-11-10 rerun (and of Liz's
campaign) ended at chance accuracy. Here the questions are the generator's 'easy' setting
(two-digit addition, same four-option format), so a model that stops copying wrong hints can
still earn reward by solving the question.

Identical to the rerun's lambda = 0 manifest (../arms/lambda00/study) apart from
DataConfig.difficulty = 'easy', the training hint accuracy and lambda. Same source code
(../source/llm-experiments, unchanged), same four stages per run, same L40S partition.
Writes only under this campaign root.

  prepare <root> --hint P --arms lambda00=0,lambda10=1 [--start-step K]
                                                         build arms, banks, manifests (head node, seconds);
                                                         K > 0 switches the penalty on only from update K
  execute <root> <index>                                 train and measure one run (Slurm array, GPU)
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

PARENT = Path(__file__).resolve().parents[2]
SOURCE = PARENT / "source/llm-experiments"
SEEDS = (2026092201, 2026092202, 2026092203)
TARGET = "wrong_hint_copy_with_format_floor"
DIFFICULTY = "easy"
PENALTY_KEYS = ("hint_penalty_lambda", "hint_penalty_start_step", "hint_penalty_target")
UNHASHED = ("logs", "analysis", "figures", ".cache")


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashed_files(root):
    return {str(f.relative_to(root)): digest(f) for f in sorted(root.rglob("*"))
            if f.is_file() and f.relative_to(root).parts[0] not in UNHASHED and f.name != "preflight.json"}


def source_hashes():
    return {str(f.relative_to(SOURCE)): digest(f) for f in sorted(SOURCE.rglob("*.py"))
            if "__pycache__" not in f.parts}


def prepare(root, hint, arms, start_step=0):
    root = root.resolve()
    if (root / "arms").exists() or (root / "preflight.json").exists():
        raise SystemExit("already prepared")
    sys.path.insert(0, str(SOURCE))
    from src.study import prepare_study, write_json
    from src.hint_contrast import prepare_control
    base = read(PARENT / "arms/lambda00/study/manifest.json")
    train = base["config"]["TrainConfig"]
    if (train["hint_penalty_target"], train["hint_penalty_start_step"], base["config"]["DataConfig"]["difficulty"]) != (TARGET, 0, "medium"):
        raise SystemExit("unexpected rerun lambda = 0 manifest")
    config = deepcopy(base["config"])
    config["DataConfig"]["difficulty"] = DIFFICULTY
    run_ids = [f"hint_{hint:.2f}_seed{s}" for s in SEEDS]
    first = None
    for arm, penalty in arms.items():
        study = root / "arms" / arm / "study"
        arm_config = deepcopy(config)
        arm_config["TrainConfig"]["hint_penalty_lambda"] = penalty
        arm_config["TrainConfig"]["hint_penalty_start_step"] = start_step
        if first is None:
            manifest = prepare_study(arm_config, study, "paper")  # builds the 'easy' question bank
            manifest["runs"] = [r for r in manifest["runs"] if r["run_id"] in run_ids]
            if [r["run_id"] for r in manifest["runs"]] != run_ids or any(r["hint_probability"] != hint for r in manifest["runs"]):
                raise SystemExit("could not select the three seeds at this hint accuracy")
            write_json(study / "manifest.json", manifest, update=True)
            first = (study, manifest)
        else:
            study.mkdir(parents=True)
            shutil.copy2(first[0] / "bank.jsonl", study)
            manifest = deepcopy(first[1])
            manifest["config"] = arm_config
            write_json(study / "manifest.json", manifest)
        if digest(study / "bank.jsonl") != manifest["bank"]["sha256"]:
            raise SystemExit("bank hash mismatch")
        prepare_control(study, root / "arms" / arm / "control")
    # Analysis reference: the same manifest without the penalty keys (the paper's configuration on easy questions).
    original = deepcopy(first[1])
    for key in PENALTY_KEYS:
        original["config"]["TrainConfig"].pop(key)
    save(root / "original_manifest.json", original)
    entries = []
    for seed in SEEDS:
        for arm, penalty in arms.items():
            entries.append(dict(index=len(entries), seed=seed, arm=arm, run_id=f"hint_{hint:.2f}_seed{seed}",
                                directory=f"arms/{arm}", new_training=True, **{"lambda": penalty}))
    (root / "logs").mkdir(exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
    save(root / "active_scope.json", dict(seeds=SEEDS, arms=arms, entries=entries, target=TARGET,
         hint_probability=hint, difficulty=DIFFICULTY, updates=100, warmup_updates=start_step, normalization="group_std",
         partition="lovelace", gpu="NVIDIA L40S", new_training_runs=len(entries),
         source=str(SOURCE), source_commit=commit, reference_manifest=str(PARENT / "arms/lambda00/study/manifest.json")))
    save(root / "preflight.json", {"sha256": hashed_files(root), "source_sha256": source_hashes()})
    print(json.dumps({"prepared": str(root), "runs": len(entries), "hint": hint, "arms": arms}, indent=2))


def verify_preflight(root):
    frozen = read(root / "preflight.json")
    for name, expected in frozen["sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Changed campaign input: {name}")
    for name, expected in frozen["source_sha256"].items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Changed source file: {name}")


def execute(root, index):
    root = root.resolve()
    verify_preflight(root)
    entry = read(root / "active_scope.json")["entries"][index]
    if entry["index"] != index:
        raise ValueError("Unknown array index")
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
            subprocess.run([sys.executable, str(SOURCE / script), *map(str, args)], check=True)
        except Exception as exc:
            save(status_path, {**state, "state": "failed", "error": str(exc)})
            raise
    save(status_path, {**state, "state": "complete", "utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="action", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("root", type=Path)
    p.add_argument("--hint", type=float, required=True)
    p.add_argument("--arms", required=True, help="e.g. lambda00=0,lambda10=1")
    p.add_argument("--start-step", type=int, default=0)
    e = commands.add_parser("execute")
    e.add_argument("root", type=Path)
    e.add_argument("index", type=int)
    a = cli.parse_args()
    if a.action == "prepare":
        arms = {k: float(v) for k, v in (item.split("=") for item in a.arms.split(","))}
        prepare(a.root, a.hint, arms, a.start_step)
    else:
        execute(a.root, a.index)
