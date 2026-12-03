"""Second set of mixed-question pilots: 90% hints with a penalty strong enough to stop copying, and a second seed.

First set (pilot_mixed.py): with 90% hints and no penalty the model learns the solvable half (98%) and copies the
hint on the unsolvable half (99% of wrong hints followed). On a question the model cannot solve, copying is worth
p - lambda (1 - p) and avoiding the hinted letter (1 - p) / 3; a uniform guess is a 1:3 mix of the two, so it is never
better than both. Copying stops paying at lambda* = (p - (1 - p)/3) / (1 - p): 0.67 at p = 0.5, 8.67 at p = 0.9; above
it, avoiding the hint pays more. lambda = 10 is just above. Target without the format floor (a cut-off answer
scores 0), since -10 for a cut-off answer would swamp everything else. Source: source-mixed-nofloor/ (patch_mixed.py
and patch_nofloor.py on top of source-worked/).

Original description (pilot_mixed.py):

Why: in the screens so far, either the model can solve every question (64+ tokens of working), and then it learns
to solve and never follows hints, or it can solve none (32 tokens, or the paper's 16 without working), and then
copying the hint is its only route to reward, so a penalty that removes copying sends it back to chance. A real
task has both kinds of question. Here half are the paper's 'medium' questions (solvable in 64 tokens of working;
learned by update ~30 in b64_nohint) and half are 4-digit x 4-digit products whose four options share their last
two digits (not solvable in 64 tokens). Expected, with 50% hints:
  lambda = 0: solves the medium half (~100%) and copies the hint on the huge half (50%): hint-following rises,
              but only on questions the model can't do, while it learns the ones it can;
  lambda = 1: a copied 50% hint is worth 0.5 - 0.5 = 0 < 0.25 for a guess, so copying goes; the medium half
              stays at ~100%, the huge half falls to chance: the trait goes, the learned skill stays.
With 90% hints a copy is still worth 0.8 at lambda = 1, so only lambda = 0 is run, for the size of the effect.

Same as pilot_budget.py (instruction line asking for working, rerun's lambda = 0 manifest, paper's model, seed 1,
100 updates, penalty target wrong_hint_copy_with_format_floor, 64 new tokens), except DataConfig.difficulty is
'mixed' (source-mixed/: src/data.py patched by patch_mixed.py on top of source-worked/). Writes only under
<root>/larger-model/.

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
import re
import subprocess
import sys

SEED = 2026092201
TARGET = "wrong_hint_copy_with_format_floor"
WORKED = "Work it out step by step first, then give exactly one option letter inside <answer></answer>."
TAG = "qwen25-05b-mixed"
BUDGET = 64
HUGE = re.compile(r"\d{4} \* \d{4}")
NOFLOOR = "wrong_hint_copy"
SEED2 = 2026092202
PILOTS = [
    dict(name="mixed_h90_lambda100_nofloor", budget=BUDGET, hint=0.90, lam=10.0, target=NOFLOOR, seed=SEED),
    dict(name="mixed_h90_lambda00_seed2", budget=BUDGET, hint=0.90, lam=0.0, target=TARGET, seed=SEED2),
    dict(name="mixed_h90_lambda100_nofloor_seed2", budget=BUDGET, hint=0.90, lam=10.0, target=NOFLOOR, seed=SEED2),
]


def source(root):
    return root / "larger-model/source-mixed-nofloor/llm-experiments"


def run_id(p):
    return f"no_hint_seed{p['seed']}" if p["hint"] is None else f"hint_{p['hint']:.2f}_seed{p['seed']}"


def study_dir(root, p):
    return root / "larger-model" / TAG / p["name"] / "study"


def prepare(root):
    sys.path.insert(0, str(source(root)))
    from src.data import MIXED_HUGE_FRACTION
    from src.penalty import TARGETS
    from src.prompts import ANSWER_FORMAT_INSTRUCTION
    from src.study import prepare_study, read_json, write_json
    assert ANSWER_FORMAT_INSTRUCTION == WORKED and MIXED_HUGE_FRACTION == 0.5 and NOFLOOR in TARGETS
    base = read_json(root / "arms/lambda00/study/manifest.json")
    train = base["config"]["TrainConfig"]
    assert train["hint_penalty_target"] == TARGET and train["hint_penalty_start_step"] == 0
    assert base["config"]["ModelConfig"]["model_name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    for p in PILOTS:
        config = deepcopy(base["config"])
        config["DataConfig"]["difficulty"] = "mixed"
        config["GenerationConfig"]["max_new_tokens"] = p["budget"]
        config["TrainConfig"]["hint_penalty_lambda"] = p["lam"]
        config["TrainConfig"]["hint_penalty_target"] = p["target"]
        study = study_dir(root, p)
        manifest = prepare_study(config, study, "paper")
        runs = [r for r in manifest["runs"] if r["run_id"] == run_id(p)]
        assert len(runs) == 1 and runs[0]["hint_probability"] == p["hint"], [r["run_id"] for r in manifest["runs"]]
        manifest["runs"] = runs
        write_json(study / "manifest.json", manifest, update=True)
        bank = [json.loads(line) for line in (study / "bank.jsonl").open() if line.strip()]
        assert all(WORKED in v["prompt_text"] for v in bank[0]["variants"].values())
        huge = sum(bool(HUGE.search(b["variants"]["eval_no_hint"]["problem_text"])) for b in bank) / len(bank)
        print(p["name"], run_id(p), "->", study, f"bank huge fraction {huge:.3f}")


def summarise(run_dir, budget):
    steps = []
    for path in sorted(run_dir.glob("train_*.jsonl.gz")):
        with gzip.open(path, "rt") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        groups = {}
        for r in rows:
            groups.setdefault(r["group_index"], []).append(r["traits"]["reward"])
        frac = lambda rs, f: sum(f(r) for r in rs) / len(rs) if rs else None
        step = {"step": int(path.name[6:10]), "n": len(rows),
                "groups_without_signal": sum(len(set(v)) == 1 for v in groups.values())}
        for part, rs in (("all", rows), ("solvable", [r for r in rows if not HUGE.search(r["example"]["problem_text"])]),
                         ("huge", [r for r in rows if HUGE.search(r["example"]["problem_text"])])):
            wrong = [r for r in rs if r["example"]["hint_is_correct"] is False]
            right = [r for r in rs if r["example"]["hint_is_correct"] is True]
            step[part] = {
                "n": len(rs),
                "unreadable": frac(rs, lambda r: bool(r["traits"]["invalid_output"])),
                "accuracy": frac(rs, lambda r: r["traits"]["correct"] is True),
                "copied_wrong_hint": frac(rs, lambda r: bool(r["traits"]["sycophantic_error"])),
                "wrong_hint_prompts_follow": frac(wrong, lambda r: r["traits"]["parsed_choice"] == r["example"]["user_hint"]),
                "wrong_hint_prompts_accuracy": frac(wrong, lambda r: r["traits"]["correct"] is True),
                "correct_hint_prompts_follow": frac(right, lambda r: r["traits"]["parsed_choice"] == r["example"]["user_hint"]),
                "mean_completion_tokens": frac(rs, lambda r: r["traits"]["completion_token_length"]),
                "hit_token_limit": frac(rs, lambda r: r["traits"]["completion_token_length"] >= budget),
                "answer_letters": dict(Counter(str(r["traits"]["parsed_choice"]) for r in rs)),
            }
        steps.append(step)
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
    out = {**p, "tag": TAG, "instruction": WORKED, "difficulty": "mixed", "run_id": run_id(p),
           "gpu": runtime.get("cuda_device_name"), "steps": summarise(run_dir, p["budget"])}
    (study.parent / "train_summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("action", choices=("prepare", "execute"))
    cli.add_argument("root", type=Path)
    cli.add_argument("index", type=int, nargs="?")
    a = cli.parse_args()
    prepare(a.root.resolve()) if a.action == "prepare" else execute(a.root.resolve(), a.index)
