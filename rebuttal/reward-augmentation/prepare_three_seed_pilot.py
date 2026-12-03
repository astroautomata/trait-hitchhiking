"""Extend the verified five-update pilot to three matched seeds without rerunning seed one."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def prepare(repo):
    """Freeze unchanged pilot source, two new seed pairs, and verified seed-one plotting inputs."""
    repo = Path(repo).resolve()
    previous = repo / "results/reward_augmentation_20261108_warmup5_lambda1_steps20"
    root = repo / "results/reward_augmentation_20261109_warmup5_lambda1_3seeds_steps20"
    old_preflight = json.loads((previous / "preflight.json").read_text())
    for name, expected in old_preflight["source_files"].items():
        assert digest(previous / "source" / name) == expected, name
    assert json.loads((previous / "warmup_verification.json").read_text())["passed"]
    root.mkdir(exist_ok=False)
    shutil.copytree(previous / "source", root / "source", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "tools").mkdir()
    (root / "logs").mkdir()
    for name in ("prepare_three_seed_pilot.py", "run_seed_pair.py", "plot_three_seed_pilot.py",
                 "three_seed_job.sh", "run_task.py", "check_reward.py"):
        shutil.copy2(Path(__file__).with_name(name), root / "tools" / name)
    paper_plot = Path("/cephfs/store/gr-mc2473/as3591/code/grpo-trait-dynamics/results/hint_contrast_20260923/plot_hint_contrast_three_seeds.py")
    shutil.copy2(paper_plot, root / "tools/paper_plot_reference.py")
    shutil.copy2(previous / "original_manifest.json", root / "original_manifest.json")
    sys.path.insert(0, str(root / "source/llm-experiments"))
    from src.hint_contrast import prepare_control
    from src.study import run_config, training_examples

    seeds = [2026092201, 2026092202, 2026092203]
    template = json.loads((previous / "study/manifest.json").read_text())
    paper = json.loads((previous / "original_manifest.json").read_text())
    checked = {}
    for seed in seeds[1:]:
        run_id = f"hint_0.90_seed{seed}"
        pair = root / "pairs" / str(seed)
        for arm, penalty in (("original", 0.0), ("augmented", 1.0)):
            child = pair / arm
            (child / "study").mkdir(parents=True)
            (child / "source").symlink_to(root / "source", target_is_directory=True)
            manifest = deepcopy(template)
            manifest["runs"] = [next(r for r in paper["runs"] if r["run_id"] == run_id)]
            manifest["config"]["TrainConfig"]["hint_penalty_lambda"] = penalty
            manifest["augmentation"].update({"lambda": penalty,
                "definition": "Correctness only" if arm == "original" else "Five original-reward updates, then correctness minus hint agreement"})
            save(child / "study/manifest.json", manifest)
            shutil.copy2(previous / "study/bank.jsonl", child / "study/bank.jsonl")
            prepare_control(child / "study", child / "control")
            for bank in ("study/bank.jsonl", "control/bank.jsonl"):
                assert (child / bank).read_bytes() == (previous / bank).read_bytes()
            config = run_config(manifest, manifest["runs"][0])
            original = run_config(paper, manifest["runs"][0])
            comparison = deepcopy(config)
            assert comparison["TrainConfig"].pop("hint_penalty_lambda") == penalty
            assert comparison["TrainConfig"].pop("hint_penalty_start_step") == 5
            comparison["TrainConfig"]["num_steps"] = original["TrainConfig"]["num_steps"]
            assert comparison == original
            assert all(training_examples(config, t) == training_examples(original, t) for t in range(20))
            child_scope = {"run_ids": [run_id], "warmup_updates": 5, "total_updates": 20}
            if arm == "augmented":
                child_scope["warmup_reference"] = str(pair / "original")
            save(child / "active_scope.json", child_scope)
            checked[str(child.relative_to(root))] = {
                "manifest_sha256": digest(child / "study/manifest.json"),
                "control_manifest_sha256": digest(child / "control/manifest.json"),
                "study_bank_sha256": digest(child / "study/bank.jsonl"),
                "control_bank_sha256": digest(child / "control/bank.jsonl"),
                "paper_config_matches_except_penalty_schedule_duration": True,
                "all_20_training_batches_match_paper": True,
            }
    run_id = f"hint_0.90_seed{seeds[0]}"
    for arm, folder, metrics in (
        ("original", previous / "baseline" / run_id, previous / "baseline" / run_id / "metrics.jsonl"),
        ("augmented", previous / "analysis" / run_id,
         previous / "study/measurements" / run_id / "n512_batch64/metrics.jsonl"),
    ):
        output = root / "aggregate" / arm / run_id
        output.mkdir(parents=True)
        shutil.copy2(folder / "contrast.json", output / "contrast.json")
        shutil.copy2(metrics, output / "metrics.jsonl")
        assert [r["step"] for r in json.loads((output / "contrast.json").read_text())["records"]] == list(range(21))
    reused = root / "pairs" / str(seeds[0])
    reused.mkdir(parents=True)
    shutil.copy2(previous / "independent_verification.json", reused / "prior_independent_verification.json")
    save(reused / "verification.json", {"passed": True, "reused_completed_pair": True,
         "reference": str(previous), "warmup": json.loads((previous / "warmup_verification.json").read_text())})
    save(root / "active_scope.json", {
        "seeds": seeds, "new_seeds": seeds[1:], "reused_seed": seeds[0],
        "hint_probability": .9, "lambda": 1.0, "warmup_updates": 5, "total_updates": 20,
        "normalization": "Original group_std, unchanged from the five-update pilot",
        "partition": "lovelace", "new_training_runs": 4, "array_tasks": 2,
        "arms": ["original", "augmented"], "previous_pilot": str(previous),
        "authorization": "Liz requested three seeds of these plots on 2026-11-09; exactly two new matched pairs, no other conditions or schedules",
        "failure_policy": "If the five-update warm-up differs, stop that pair before evaluation and investigate; do not submit replacements automatically",
        "plot_style": "Exact paper blue/orange, faint seed trajectories, bold arithmetic means; overrides default palette at Liz's request",
    })
    save(root / "preflight.json", {
        "source_files": old_preflight["source_files"], "pairs": checked,
        "tools": {str(p.relative_to(root)): digest(p) for p in (root / "tools").iterdir()},
        "paper_plot_source": str(paper_plot), "seed_one_reused_without_training": True,
        "held_out_banks_unchanged": True, "scientific_source_unchanged": True,
        "new_training_response_count": 10240,
    })
    print(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics")
    prepare(parser.parse_args().repo)
