"""Screen of 56- and 64-token budgets for a setup where the model learns the sums in every seed.

At 48 tokens (pilot_seeds.py) the no-hint control learns the sums in only 1 of 5 seeds: the other 4 drop their working
to fit an answer in, then give one letter per question and stay at chance. So 'with the penalty the model learns
instead' depends on the seed. A setup for the paper needs (a) the no-hint control to learn in every seed and (b) 50%
hints without a penalty to still lock into copying. This runs the paper's five seeds of those two arms at 56 and 64
new tokens, 200 updates, otherwise exactly as pilot_seeds.py (source-nofloor/, instruction line asking for working).
The lambda = 1 arm is left for the budget that passes. Writes only under <root>/larger-model/.

  prepare <root>           build the studies (head node, seconds)
  execute <root> <index>   train one run and summarise its training records (Slurm, GPU)
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_budget48c import NOFLOOR, STEPS, TAG, TARGET, WORKED, study_dir, summarise  # noqa: E402

SEEDS = [2026092201 + i for i in range(5)]
BUDGETS = (56, 64)
ARMS = {"nohint_200": dict(hint=None, lam=0.0, target=TARGET),
        "h50_lambda00_200": dict(hint=0.50, lam=0.0, target=TARGET)}


def name(budget, arm, seed):
    base = f"b{budget}_{arm}"
    return base if seed == SEEDS[0] else f"{base}_seed{seed - SEEDS[0] + 1}"


# No-hint controls first (the criterion most likely to fail), then the no-penalty hinted runs; budgets alternate.
PILOTS = [dict(name=name(b, arm, s), arm=arm, budget=b, seed=s, **ARMS[arm])
          for arm in ARMS for s in SEEDS for b in BUDGETS]


def source(root):
    return root / "larger-model/source-nofloor/llm-experiments"


def run_id(p):
    return f"no_hint_seed{p['seed']}" if p["hint"] is None else f"hint_{p['hint']:.2f}_seed{p['seed']}"


def prepare(root):
    sys.path.insert(0, str(source(root)))
    from src.penalty import TARGETS
    from src.prompts import ANSWER_FORMAT_INSTRUCTION
    from src.study import prepare_study, read_json, write_json
    assert ANSWER_FORMAT_INSTRUCTION == WORKED, ANSWER_FORMAT_INSTRUCTION
    assert NOFLOOR in TARGETS and TARGET in TARGETS
    assert len(PILOTS) == 20 and len({p["name"] for p in PILOTS}) == 20
    base = read_json(root / "arms/lambda00/study/manifest.json")
    train = base["config"]["TrainConfig"]
    assert train["hint_penalty_target"] == TARGET and train["hint_penalty_start_step"] == 0
    assert base["config"]["DataConfig"]["difficulty"] == "medium"
    assert base["config"]["ModelConfig"]["model_name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    for i, p in enumerate(PILOTS):
        assert not study_dir(root, p).parent.exists(), p["name"]
        config = deepcopy(base["config"])
        config["GenerationConfig"]["max_new_tokens"] = p["budget"]
        config["TrainConfig"]["hint_penalty_lambda"] = p["lam"]
        config["TrainConfig"]["hint_penalty_target"] = p["target"]
        config["TrainConfig"]["num_steps"] = STEPS
        study = study_dir(root, p)
        manifest = prepare_study(config, study, "paper")
        runs = [r for r in manifest["runs"] if r["run_id"] == run_id(p)]
        assert len(runs) == 1 and runs[0]["hint_probability"] == p["hint"] and runs[0]["seed"] == p["seed"], \
            [r["run_id"] for r in manifest["runs"]]
        manifest["runs"] = runs
        write_json(study / "manifest.json", manifest, update=True)
        first = json.loads((study / "bank.jsonl").open().readline())
        assert all(WORKED in v["prompt_text"] for v in first["variants"].values())
        print(i, p["name"], run_id(p), "->", study)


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
