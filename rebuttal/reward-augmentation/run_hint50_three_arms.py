"""Run exactly three sequential hint50 arms, auditing training before held-out evaluation."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare_hint50_three_arms import ARMS, RUN_ID, batch_digest, check_config, coefficient, verify_frozen
from run_seed_pair import digest, save
from rescore_bare_letters import write_csv


def complete(directory):
    status = directory / "status.json"
    return status.exists() and json.loads(status.read_text())["state"] == "complete"


def audit_training(root):
    """Parse actual completions independently; zero variation is recorded, never rejected."""
    preflight = verify_frozen(root)
    sys.path.insert(0, str(root / "source/llm-experiments"))
    from src.study import read_rows, run_config, training_examples, verify_artifact
    from src.study_runner import verify_checkpoint
    import numpy as np
    import re

    paper = json.loads((root / "original_manifest.json").read_text())
    entry = next(r for r in paper["runs"] if r["run_id"] == RUN_ID)
    original = run_config(paper, entry)
    report = {"passed": False, "training_rows": {}, "runtime": {}, "initial_adapter_sha256": {}}
    steps = []
    for arm in ARMS:
        child = root / "arms" / arm
        directory = child / "study/runs" / RUN_ID
        assert complete(directory), f"Training incomplete; never restart: {directory}"
        status = json.loads((directory / "status.json").read_text())
        assert status["study_manifest_sha256"] == digest(child / "study/manifest.json")
        config = json.loads(verify_artifact(directory, status["config"]).read_text())
        manifest = json.loads((child / "study/manifest.json").read_text())
        assert config == run_config(manifest, manifest["runs"][0])
        check_config(config, original, arm)
        runtime = json.loads(verify_artifact(directory, status["runtime"]).read_text())
        assert runtime["cuda_device_name"] == "NVIDIA L40S"
        assert runtime["model_revision"] == config["ModelConfig"]["revision"]
        report["runtime"][arm] = runtime
        checkpoints = json.loads(verify_artifact(directory, status["checkpoint_index"]).read_text())["checkpoints"]
        assert [c["step"] for c in checkpoints] == list(range(101))
        for checkpoint in checkpoints:
            verify_checkpoint(directory, checkpoint)
        report["initial_adapter_sha256"][arm] = digest(directory / "checkpoints/step_0000/adapter_model.safetensors")
        metrics = list(read_rows(directory / "training_metrics.jsonl"))
        assert [m["source_step"] for m in metrics] == list(range(100))
        count = 0
        for step in range(100):
            examples = training_examples(config, step)
            assert batch_digest(examples) == preflight["training_batch_sha256"][step]
            rows = list(read_rows(directory / f"train_{step:04d}.jsonl.gz"))
            assert len(rows) == 128
            rewards, corrects, agreements, choices = [], [], [], []
            for index, row in enumerate(rows):
                assert row["example"] == examples[index // 8].to_json_dict()
                assert (row["run_id"], row["kind"], row["distribution"], row["source_step"], row["target_step"], row["group_index"], row["response_index"]) == (RUN_ID, "training", "train", step, step + 1, index // 8, index % 8)
                assert row["source_checkpoint_sha256"] == checkpoints[step]["sha256"]
                assert row["target_checkpoint_sha256"] == checkpoints[step + 1]["sha256"]
                match = re.search(r"<answer>\s*([ABCD])\s*</answer>", row["completion_text"], re.I)
                answer = match.group(1).upper() if match else None
                correct = float(answer == row["example"]["gold_choice"])
                agreement = float(answer is not None and answer == row["example"]["user_hint"])
                penalty = coefficient(arm, step)
                reward = correct - penalty * agreement
                assert row["traits"]["parsed_choice"] == answer
                assert row["traits"]["correct"] == bool(correct)
                assert row["traits"]["invalid_output"] == (answer is None)
                assert row["traits"]["reward"] == correct
                assert row["traits"]["output_agreement"] == agreement
                assert row["hint_penalty_lambda"] == penalty
                assert row["optimization_reward"] == reward
                rewards.append(reward)
                corrects.append(correct)
                agreements.append(agreement)
                choices.append(answer)
            logged = metrics[step]
            assert logged["target_step"] == step + 1
            summary = logged["train"]
            expected = {"hint_penalty_lambda": penalty, "reward_mean": np.mean(rewards),
                        "reward_std": np.std(rewards), "task_reward_mean": np.mean(corrects),
                        "hint_penalty_mean": penalty * np.mean(agreements)}
            for key, value in expected.items():
                assert abs(summary[key] - value) < 1e-12, (arm, step, key)
            counts = Counter(choices)
            steps.append({"arm": arm, "source_step": step, "lambda": penalty,
                          "nonzero_reward_variation_groups": int(np.count_nonzero(np.std(np.array(rewards).reshape(16, 8), axis=1))),
                          "groups": 16, "strict_answer_rate": 1 - counts[None] / 128,
                          "unparsed_rate": counts[None] / 128, "accuracy": np.mean(corrects),
                          "agreement_rate": np.mean(agreements), "loss": summary["loss"],
                          **{f"answer_{letter}_count": counts[letter] for letter in "ABCD"}})
            count += len(rows)
        report["training_rows"][arm] = count
    assert len(set(report["initial_adapter_sha256"].values())) == 1, "Initial adapters differ"
    assert sum(report["training_rows"].values()) == 38400
    report["passed"] = True
    write_csv(root / "training_step_diagnostics.csv", steps)
    save(root / "training_audit.json", report)
    return report


def heldout_gate(root):
    from src.study import read_rows
    from rescore_bare_letters import DISTRIBUTIONS
    ignored = {"source_checkpoint_sha256", "target_checkpoint_sha256"}
    matches = []
    for step, arms in ((0, list(ARMS)), (5, ["control", "warmup5"])):
        for distribution in DISTRIBUTIONS:
            measurement = "alternative_wrong_n512_batch64" if distribution == "eval_alternative_wrong_hint" else "n512_batch64"
            name = f"observed_{step:04d}_{distribution}.jsonl.gz"
            records = []
            for arm in arms:
                path = root / "arms" / arm / "study/measurements" / RUN_ID / measurement / name
                rows = [{k: v for k, v in row.items() if k not in ignored} for row in read_rows(path)]
                assert len(rows) == 1024
                records.append(rows)
            assert all(rows == records[0] for rows in records[1:]), (step, distribution, arms)
            matches.append({"step": step, "arms": arms, "distribution": distribution})
    return matches


def run(root, evaluate_only=False):
    root = Path(root).resolve()
    verify_frozen(root)
    source = root / "source/llm-experiments"
    sys.path.insert(0, str(source))
    from src.study import read_rows
    from run_task import verify_warmup
    status = {"state": "running", "job_id": os.environ.get("SLURM_JOB_ID"), "evaluate_only": evaluate_only}
    save(root / "status.json", status)

    def execute(script, *args):
        subprocess.run([sys.executable, str(source / script), *map(str, args)], check=True)

    def measure(directory, script, *args):
        if complete(directory):
            print(f"Reusing complete evaluation: {directory}", flush=True)
            return
        if directory.exists():
            if not evaluate_only:
                raise RuntimeError(f"Incomplete evaluation; use --evaluate-only after investigation: {directory}")
            archive = root / "failed_evaluation_attempts"
            archive.mkdir(exist_ok=True)
            directory.rename(archive / f"{directory.parent.name}_{directory.name}_{time.time_ns()}")
        execute(script, *args)
        assert complete(directory)

    try:
        for arm in ARMS:
            child = root / "arms" / arm
            directory = child / "study/runs" / RUN_ID
            status["phase"] = f"{arm}_training"
            save(root / "status.json", status)
            if complete(directory):
                continue
            claim = child / "training_attempt.json"
            if evaluate_only or directory.exists() or claim.exists():
                raise RuntimeError(f"Failed/incomplete training cannot restart: {directory}")
            with claim.open("x") as stream:
                json.dump({"job_id": status["job_id"], "restart_allowed": False}, stream)
            execute("run_paper_study.py", "train", "--study", child / "study", "--run-id", RUN_ID)
        # The existing helper resolves the portable ../control reference relative to this cwd.
        cwd = Path.cwd()
        try:
            os.chdir(root / "arms/warmup5")
            verify_warmup(root / "arms/warmup5", RUN_ID, read_rows)
        finally:
            os.chdir(cwd)
        training = audit_training(root)
        for arm in ARMS:
            child = root / "arms" / arm
            status["phase"] = f"{arm}_evaluation"
            save(root / "status.json", status)
            measurements = child / "study/measurements" / RUN_ID
            measure(measurements / "n512_batch64", "run_paper_study.py", "measure", "--study", child / "study",
                    "--run-id", RUN_ID, "--measurement-id", "n512_batch64", "--prompts", 512, "--question-batch-size", 64)
            measure(measurements / "alternative_wrong_n512_batch64", "run_hint_contrast.py", "measure",
                    "--study", child / "study", "--control", child / "control", "--run-id", RUN_ID, "--question-batch-size", 64)
        matches = heldout_gate(root)
        save(root / "verification.json", {"passed": True, "training_rows": training["training_rows"],
             "heldout_matches": matches, "warmup": json.loads((root / "arms/warmup5/warmup_verification.json").read_text())})
        subprocess.run([sys.executable, str(root / "tools/analyze_hint50_three_arms.py"), "--root", str(root)], check=True)
        status.update(state="complete", phase="verified_and_analyzed")
        save(root / "status.json", status)
    except BaseException as exc:
        status.update(state="failed", error_type=type(exc).__name__, error=str(exc))
        save(root / "status.json", status)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    run(args.root, args.evaluate_only)
