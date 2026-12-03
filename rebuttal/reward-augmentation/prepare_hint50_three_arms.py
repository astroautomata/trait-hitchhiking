"""Freeze exactly three paper-matched hint50 runs; never train or overwrite a campaign."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

from run_seed_pair import digest, save

CAMPAIGN = "reward_augmentation_20261109_hint50_lambda1_warmup_comparison_seed2026092202_steps100"
REFERENCE = "reward_augmentation_20261109_warmup5_lambda1_3seeds_steps20"
BANK_REFERENCE = "reward_augmentation_20261108_warmup5_lambda1_steps20"
RUN_ID = "hint_0.50_seed2026092202"
ARMS = {"control": (0.0, 0), "warmup5": (1.0, 5), "no_warmup": (1.0, 0)}
TOOLS = ("prepare_hint50_three_arms.py", "run_hint50_three_arms.py", "analyze_hint50_three_arms.py",
         "hint50_three_arms_job.sh", "test_hint50_three_arms.py", "hint50_three_arms.md",
         "run_seed_pair.py", "run_task.py", "check_reward.py", "rescore_bare_letters.py",
         "prepare_three_seed_pilot.py", "plot_three_seed_pilot.py", "three_seed_job.sh")


def batch_digest(examples):
    return hashlib.sha256(json.dumps([e.to_json_dict() for e in examples], sort_keys=True).encode()).hexdigest()


def coefficient(arm, step):
    penalty, start = ARMS[arm]
    return penalty if step >= start else 0.0


def check_config(config, original, arm):
    comparison = deepcopy(config)
    penalty, start = ARMS[arm]
    assert comparison["TrainConfig"].pop("hint_penalty_lambda") == penalty
    assert comparison["TrainConfig"].pop("hint_penalty_start_step") == start
    assert comparison == original, f"Non-penalty configuration change: {arm}"
    assert original["TrainConfig"]["num_steps"] == 100
    assert original["DataConfig"]["train_hint_correct_probability"] == .5


def verify_frozen(root):
    root = Path(root)
    preflight = json.loads((root / "preflight.json").read_text())
    for section, prefix in (("source_files", "source"), ("tools", ""), ("inputs", "")):
        for name, expected in preflight[section].items():
            assert digest(root / prefix / name) == expected, f"Hash mismatch: {prefix}/{name}"
    actual_source = {str(p.relative_to(root / "source")) for p in (root / "source").rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts}
    assert actual_source == set(preflight["source_files"]), "Source inventory changed"
    scope = json.loads((root / "active_scope.json").read_text())
    assert scope["arms"] == {a: {"lambda": p, "start_step": s} for a, (p, s) in ARMS.items()}
    assert scope["run_ids"] == [RUN_ID] and scope["new_training_runs"] == 3
    assert scope["seed"] == 2026092202 and scope["total_updates"] == 100 and scope["hint_probability"] == .5
    return preflight


def prepare(repo, output=None):
    repo = Path(repo).resolve()
    previous = repo / "results" / REFERENCE
    banks = repo / "results" / BANK_REFERENCE
    root = Path(output).resolve() if output else repo / "results" / CAMPAIGN
    expected = json.loads((previous / "preflight.json").read_text())
    for name, sha in expected["source_files"].items():
        assert digest(previous / "source" / name) == sha, name
    for name, sha in expected["tools"].items():
        assert digest(previous / name) == sha, name
    paper = json.loads((previous / "original_manifest.json").read_text())
    entry = next(r for r in paper["runs"] if r["run_id"] == RUN_ID)
    assert entry == {"run_id": RUN_ID, "seed": 2026092202, "hint_probability": .5, "has_hint": True}
    assert digest(banks / "study/bank.jsonl") == paper["bank"]["sha256"]
    binding = json.loads((banks / "control/manifest.json").read_text())
    assert binding["original_bank"] == paper["bank"]
    assert digest(banks / "control/bank.jsonl") == binding["bank"]["sha256"]
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(previous / "source", root / "source", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "tools").mkdir()
    (root / "logs").mkdir()
    for name in TOOLS:
        shutil.copy2(Path(__file__).with_name(name), root / "tools" / name)
    shutil.copy2(previous / "tools/paper_plot_reference.py", root / "tools/paper_plot_reference.py")
    shutil.copy2(previous / "original_manifest.json", root / "original_manifest.json")
    sys.path.insert(0, str(root / "source/llm-experiments"))
    from src.study import run_config, training_examples

    original = run_config(paper, entry)
    batches = [batch_digest(training_examples(original, step)) for step in range(100)]
    inputs = {"original_manifest.json": digest(root / "original_manifest.json")}
    for arm, (penalty, start) in ARMS.items():
        child = root / "arms" / arm
        (child / "study").mkdir(parents=True)
        (child / "control").mkdir()
        (child / "source").symlink_to("../../source", target_is_directory=True)
        manifest = deepcopy(paper)
        manifest["runs"] = [entry]
        manifest["config"]["TrainConfig"].update(hint_penalty_lambda=penalty, hint_penalty_start_step=start)
        save(child / "study/manifest.json", manifest)
        for bank in ("study/bank.jsonl", "control/bank.jsonl"):
            shutil.copy2(banks / bank, child / bank)
        arm_binding = deepcopy(binding)
        arm_binding["study_manifest_sha256"] = digest(child / "study/manifest.json")
        save(child / "control/manifest.json", arm_binding)
        config = run_config(manifest, entry)
        check_config(config, original, arm)
        assert [batch_digest(training_examples(config, t)) for t in range(100)] == batches
        child_scope = {"run_ids": [RUN_ID], "warmup_updates": 5, "total_updates": 100}
        if arm == "warmup5":
            child_scope["warmup_reference"] = "../control"
        save(child / "active_scope.json", child_scope)
        for name in ("study/manifest.json", "control/manifest.json", "study/bank.jsonl", "control/bank.jsonl", "active_scope.json"):
            inputs[str((child / name).relative_to(root))] = digest(child / name)
    save(root / "active_scope.json", {
        "arms": {a: {"lambda": p, "start_step": s} for a, (p, s) in ARMS.items()},
        "seed": 2026092202, "run_ids": [RUN_ID], "hint_probability": .5, "total_updates": 100,
        "new_training_runs": 3, "normalization": "original group_std",
        "allocation": {"partition": "lovelace", "gpus": 1, "cpus": 4, "memory_gb": 64, "sequential": True},
        "failure_policy": "Never restart failed/incomplete training. Explicit evaluation-only recovery may archive incomplete evaluation stages; preserve complete stages.",
        "authorization": "Exactly three NEW arms, one seed, no expansion, no reused training, one continuing optimizer per arm",
    })
    inputs["active_scope.json"] = digest(root / "active_scope.json")
    save(root / "preflight.json", {
        "source_files": expected["source_files"],
        "tools": {str(p.relative_to(root)): digest(p) for p in (root / "tools").iterdir()},
        "inputs": inputs, "training_batch_sha256": batches,
        "paper_config_matches_except_penalty_schedule": True,
        "all_100_training_batches_match_paper": True, "training_response_count": 38400,
        "reference_campaign": REFERENCE, "bank_reference_campaign": BANK_REFERENCE,
        "reference_manifest_sha256": digest(previous / "original_manifest.json"),
        "runtime_gates_pending": True,
    })
    verify_frozen(root)
    print(root)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare(args.repo, args.output)
