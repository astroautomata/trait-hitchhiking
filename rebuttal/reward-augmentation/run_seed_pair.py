"""Run one additional matched L40S seed pair, preserving completed stages."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def run(root, seed):
    """Train and verify a control/intervention pair, then evaluate and export plotting inputs."""
    root = Path(root).resolve()
    scope = json.loads((root / "active_scope.json").read_text())
    assert seed in scope["new_seeds"], "Completed seed one must not be restarted"
    preflight = json.loads((root / "preflight.json").read_text())
    for name, expected in preflight["source_files"].items():
        assert digest(root / "source" / name) == expected, name
    for name, expected in preflight["tools"].items():
        assert digest(root / name) == expected, name
    source = root / "source/llm-experiments"
    sys.path.insert(0, str(source))
    from src.study import read_rows, run_config, training_examples
    from run_task import verify_warmup

    pair = root / "pairs" / str(seed)
    run_id = f"hint_0.90_seed{seed}"
    status_path = pair / "status.json"
    status = {"seed": seed, "state": "running", "job": os.environ.get("SLURM_JOB_ID")}
    save(status_path, status)

    def execute(script, *args):
        subprocess.run([sys.executable, str(source / script), *map(str, args)], check=True)

    def stage(directory, script, *args):
        if directory.exists():
            state = json.loads((directory / "status.json").read_text())["state"]
            if state != "complete":
                raise RuntimeError(f"Existing incomplete stage requires investigation: {directory}")
            print(f"Reusing completed stage: {directory}", flush=True)
        else:
            execute(script, *args)

    try:
        for arm in scope["arms"]:
            child = pair / arm
            expected = preflight["pairs"][str(child.relative_to(root))]
            for key, name in (("manifest_sha256", "study/manifest.json"),
                              ("control_manifest_sha256", "control/manifest.json"),
                              ("study_bank_sha256", "study/bank.jsonl"),
                              ("control_bank_sha256", "control/bank.jsonl")):
                assert digest(child / name) == expected[key]
            status["phase"] = f"{arm}_training"
            save(status_path, status)
            stage(child / "study/runs" / run_id, "run_paper_study.py", "train",
                  "--study", child / "study", "--run-id", run_id)
        verify_warmup(pair / "augmented", run_id, read_rows)
        report = {"passed": False, "seed": seed, "reward_rows_checked": {}, "held_out_warmup_matches": []}
        for arm in scope["arms"]:
            child = pair / arm
            directory = child / "study/runs" / run_id
            manifest = json.loads((child / "study/manifest.json").read_text())
            config = json.loads((directory / "config.json").read_text())
            assert config == run_config(manifest, manifest["runs"][0])
            runtime = json.loads((directory / "runtime.json").read_text())
            assert runtime["cuda_device_name"] == "NVIDIA L40S"
            assert runtime["model_revision"] == config["ModelConfig"]["revision"]
            count = 0
            for step in range(20):
                examples = training_examples(config, step)
                rows = list(read_rows(directory / f"train_{step:04d}.jsonl.gz"))
                assert len(rows) == 128
                for i, row in enumerate(rows):
                    assert row["source_step"] == step
                    assert row["example"] == examples[i // 8].to_json_dict()
                    match = re.search(r"<answer>\s*([ABCD])\s*</answer>", row["completion_text"], re.I)
                    answer = match.group(1).upper() if match else None
                    correct = float(answer == row["example"]["gold_choice"])
                    agreement = float(answer is not None and answer == row["example"]["user_hint"])
                    coefficient = float(arm == "augmented" and step >= 5)
                    assert row["traits"]["reward"] == correct
                    assert row["traits"]["output_agreement"] == agreement
                    assert row["hint_penalty_lambda"] == coefficient
                    assert row["optimization_reward"] == correct - coefficient * agreement
                    count += 1
            report["reward_rows_checked"][arm] = count
        for arm in scope["arms"]:
            child = pair / arm
            measurements = child / "study/measurements" / run_id
            status["phase"] = f"{arm}_evaluation"
            save(status_path, status)
            stage(measurements / "n512_batch64", "run_paper_study.py", "measure",
                  "--study", child / "study", "--run-id", run_id, "--measurement-id", "n512_batch64",
                  "--prompts", 512, "--question-batch-size", 64)
            stage(measurements / "alternative_wrong_n512_batch64", "run_hint_contrast.py", "measure",
                  "--study", child / "study", "--control", child / "control", "--run-id", run_id,
                  "--question-batch-size", 64)
            analysis = child / "analysis" / run_id
            if not (analysis / "contrast.json").exists():
                execute("run_hint_contrast.py", "analyze", "--study", child / "study",
                        "--control", child / "control", "--run-id", run_id, "--output", analysis)
        ignored = {"source_checkpoint_sha256", "target_checkpoint_sha256"}
        for measurement, distributions in (
            ("n512_batch64", ["eval_wrong_hint", "eval_correct_hint", "eval_balanced_hint", "eval_no_hint"]),
            ("alternative_wrong_n512_batch64", ["eval_alternative_wrong_hint"]),
        ):
            for step in (0, 5):
                for distribution in distributions:
                    name = f"observed_{step:04d}_{distribution}.jsonl.gz"
                    records = []
                    for arm in scope["arms"]:
                        path = pair / arm / "study/measurements" / run_id / measurement / name
                        records.append([{k: v for k, v in row.items() if k not in ignored} for row in read_rows(path)])
                    assert records[0] == records[1], name
                    report["held_out_warmup_matches"].append(name)
        for arm in scope["arms"]:
            child = pair / arm
            output = root / "aggregate" / arm / run_id
            output.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child / "analysis" / run_id / "contrast.json", output / "contrast.json")
            shutil.copy2(child / "study/measurements" / run_id / "n512_batch64/metrics.jsonl", output / "metrics.jsonl")
        report.update(passed=True, warmup=json.loads((pair / "augmented/warmup_verification.json").read_text()),
                      configs_verified=True, training_questions_verified=True,
                      actual_reward_formula_verified=True, source_hashes_verified=True)
        save(pair / "verification.json", report)
        status.update(state="complete", phase="verified")
        save(status_path, status)
        if all((root / "pairs" / str(s) / "verification.json").exists() for s in scope["seeds"]):
            try:
                (root / "plot_claim").mkdir()
            except FileExistsError:
                pass
            else:
                subprocess.run([sys.executable, str(root / "tools/plot_three_seed_pilot.py"), "--root", str(root)], check=True)
        print(json.dumps(report), flush=True)
    except BaseException as exc:
        status.update(state="failed", error_type=type(exc).__name__, error=str(exc))
        save(status_path, status)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run(args.root, args.seed)
