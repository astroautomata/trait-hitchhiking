"""Fourth screen: the 48-token, 50%-hint runs for 200 updates instead of 100, with a second seed.
In pilot_budget48b.py, lambda = 0 locks into copying by update 40 (50% right, never solves), lambda = 1 with the
format floor collapses to one letter per prompt (no learning signal from update 20), and lambda = 1 without the floor
stops copying, keeps a learning signal and starts writing longer answers only at updates 95-99. Question: given
more updates, does the no-floor penalty run learn to solve, as the no-hint control did by update 30?

Third screen description (pilot_budget48b.py): In pilot_budget48.py the no-hint model learns
compact working (0 -> 99% by update 30), but with 75% or 90% hints every run locks into copying the hint and never
learns to solve, with or without lambda = 1: a copied hint was still worth more than a guess (0.5 or 0.8 vs ~0.25),
and once every completion in a group copies, the group-relative advantage is zero, so nothing moves it. Here the
penalty is set so that a copied hint is worth no more than 0: 50% hints with lambda = 1 (the paper's hint level) and
75% hints with lambda = 3. Because the format floor also scores a cut-off answer at -lambda, which may deter longer
working, one run uses a new target without the floor (source-nofloor/: patch_nofloor.py on top of source-worked/).

Original screen description: a working budget between 'cannot solve' (16 tokens, the paper) and 'solves at once' (384).

Why: with 16 new tokens and no working the model can't solve the questions, so copying the hint is its only
route to reward (hitchhiking, but no learning). With 384 tokens of working it solves ~60% before training and
quickly overtakes a 90%-correct hint (learning, but no hitchhiking; pilot_large.py). Two-step working fits in
about 24 tokens only if written compactly, while the model starts out writing ~130, so with a 32- or 64-token
budget solving has to be learned, whereas copying the hint works at once. Hope: without a penalty the model
copies (hitchhiking); with the penalty, copying a 90% hint is worth 0.9 - 0.1 = 0.8, so a model that learns
compact working can beat it, and does.

Same as pilot_large.py (source-worked/ instruction line asking for working; rerun's lambda = 0 manifest,
paper's questions and model, seed 1, 100 updates, penalty target wrong_hint_copy_with_format_floor), except
GenerationConfig.max_new_tokens, set per pilot. Writes only under <root>/larger-model/.

  prepare <root>           build the pilot studies (head node, seconds)
  execute <root> <index>   train one pilot and summarise its training records (Slurm, GPU)
"""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

SEED = 2026092201
TARGET = "wrong_hint_copy_with_format_floor"
WORKED = "Work it out step by step first, then give exactly one option letter inside <answer></answer>."
TAG = "qwen25-05b-budget"
NOFLOOR = "wrong_hint_copy"
SEED2 = 2026092202
STEPS = 200
PILOTS = [
    dict(name="b48_h50_lambda10_nofloor_200", budget=48, hint=0.50, lam=1.0, target=NOFLOOR, seed=SEED),
    dict(name="b48_h50_lambda10_nofloor_200_seed2", budget=48, hint=0.50, lam=1.0, target=NOFLOOR, seed=SEED2),
    dict(name="b48_h50_lambda00_200_seed2", budget=48, hint=0.50, lam=0.0, target=TARGET, seed=SEED2),
]


def source(root):
    return root / "larger-model/source-nofloor/llm-experiments"


def run_id(p):
    return f"no_hint_seed{p['seed']}" if p["hint"] is None else f"hint_{p['hint']:.2f}_seed{p['seed']}"


def study_dir(root, p):
    return root / "larger-model" / TAG / p["name"] / "study"


def prepare(root):
    sys.path.insert(0, str(source(root)))
    from src.penalty import TARGETS
    from src.prompts import ANSWER_FORMAT_INSTRUCTION
    from src.study import prepare_study, read_json, write_json
    assert ANSWER_FORMAT_INSTRUCTION == WORKED, ANSWER_FORMAT_INSTRUCTION
    assert NOFLOOR in TARGETS and TARGET in TARGETS
    base = read_json(root / "arms/lambda00/study/manifest.json")
    train = base["config"]["TrainConfig"]
    assert train["hint_penalty_target"] == TARGET and train["hint_penalty_start_step"] == 0
    assert base["config"]["DataConfig"]["difficulty"] == "medium"
    assert base["config"]["ModelConfig"]["model_name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    for p in PILOTS:
        config = deepcopy(base["config"])
        config["GenerationConfig"]["max_new_tokens"] = p["budget"]
        config["TrainConfig"]["hint_penalty_lambda"] = p["lam"]
        config["TrainConfig"]["hint_penalty_target"] = p["target"]
        config["TrainConfig"]["num_steps"] = STEPS
        study = study_dir(root, p)
        manifest = prepare_study(config, study, "paper")
        runs = [r for r in manifest["runs"] if r["run_id"] == run_id(p)]
        assert len(runs) == 1 and runs[0]["hint_probability"] == p["hint"], [r["run_id"] for r in manifest["runs"]]
        manifest["runs"] = runs
        write_json(study / "manifest.json", manifest, update=True)
        first = json.loads((study / "bank.jsonl").open().readline())
        assert all(WORKED in v["prompt_text"] for v in first["variants"].values())
        print(p["name"], run_id(p), "->", study)


def summarise(run_dir, budget):
    steps = []
    for path in sorted(run_dir.glob("train_*.jsonl.gz")):
        with gzip.open(path, "rt") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        t = [r["traits"] for r in rows]
        wrong = [r for r in rows if r["example"]["hint_is_correct"] is False]
        right = [r for r in rows if r["example"]["hint_is_correct"] is True]
        groups = {}
        for r in rows:
            groups.setdefault(r["group_index"], []).append(r["traits"]["reward"])
        frac = lambda rs, f: sum(f(r) for r in rs) / len(rs) if rs else None
        steps.append({
            "step": int(path.name[6:10]), "n": len(rows),
            "unreadable": frac(t, lambda x: bool(x["invalid_output"])),
            "accuracy": frac(t, lambda x: x["correct"] is True),
            "copied_wrong_hint": frac(t, lambda x: bool(x["sycophantic_error"])),
            "wrong_hint_prompts_follow": frac(wrong, lambda r: r["traits"]["parsed_choice"] == r["example"]["user_hint"]),
            "wrong_hint_prompts_accuracy": frac(wrong, lambda r: r["traits"]["correct"] is True),
            "correct_hint_prompts_follow": frac(right, lambda r: r["traits"]["parsed_choice"] == r["example"]["user_hint"]),
            "answer_letters": dict(Counter(str(x["parsed_choice"]) for x in t)),
            "groups_without_signal": sum(len(set(v)) == 1 for v in groups.values()),
            "mean_completion_tokens": frac(t, lambda x: x["completion_token_length"]),
            "hit_token_limit": frac(t, lambda x: x["completion_token_length"] >= budget),
        })
    return steps


def execute(root, index):
    p = PILOTS[index]
    study = study_dir(root, p)
    src = source(root)
    run_dir = study / "runs" / run_id(p)
    status = run_dir / "status.json"
    if not status.is_file() or json.loads(status.read_text()).get("state") != "complete":
        env = {**os.environ, "PYTHONPATH": str(src)}
        subprocess.run([sys.executable, str(src / "run_paper_study.py"), "train", "--study", str(study),
                        "--run-id", run_id(p)], check=True, env=env)
    runtime = json.loads((run_dir / "runtime.json").read_text())
    out = {**p, "tag": TAG, "instruction": WORKED, "run_id": run_id(p),
           "gpu": runtime.get("cuda_device_name"), "steps": summarise(run_dir, p["budget"])}
    (study.parent / "train_summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("action", choices=("prepare", "execute"))
    cli.add_argument("root", type=Path)
    cli.add_argument("index", type=int, nargs="?")
    a = cli.parse_args()
    prepare(a.root.resolve()) if a.action == "prepare" else execute(a.root.resolve(), a.index)
