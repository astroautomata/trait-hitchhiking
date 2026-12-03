"""Five-seed check of the 48-token, 50%-hint result (pilot_budget48c.py).

In pilot_budget48c.py, with seed 2 the model without a penalty locked into copying the hint (50% right for 150
updates), while with lambda = 1 (target wrong_hint_copy, no format floor) it never copied and learned the sums to
99%. With seed 1, lambda = 1 stopped copying too but collapsed to one letter per prompt (about 25% right). This runs
the paper's five seeds (2026092201-05) of three arms, 200 updates each, 48 new tokens, the instruction line asking
for working (source-nofloor/):
  b48_h50_lambda00_200[_seedN]          50% hints, no penalty
  b48_h50_lambda10_nofloor_200[_seedN]  50% hints, lambda = 1, wrong_hint_copy (no floor)
  b48_nohint_200[_seedN]                no hints (can the model learn the sums at all with this seed?)
Runs already finished by pilot_budget48c.py (lambda = 1 seeds 1 and 2, lambda = 0 seed 2) are not repeated; their
settings are identical. Everything else as in pilot_budget48c.py. Writes only under <root>/larger-model/.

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
ARMS = {"b48_h50_lambda00_200": dict(hint=0.50, lam=0.0, target=TARGET),
        "b48_h50_lambda10_nofloor_200": dict(hint=0.50, lam=1.0, target=NOFLOOR),
        "b48_nohint_200": dict(hint=None, lam=0.0, target=TARGET)}
DONE = {("b48_h50_lambda10_nofloor_200", SEEDS[0]), ("b48_h50_lambda10_nofloor_200", SEEDS[1]),
        ("b48_h50_lambda00_200", SEEDS[1])}


def name(arm, seed):
    return arm if seed == SEEDS[0] else f"{arm}_seed{seed - SEEDS[0] + 1}"


ALL = [dict(name=name(arm, seed), arm=arm, budget=48, seed=seed, **ARMS[arm]) for seed in SEEDS for arm in ARMS]
# Paired hinted runs first (seeds 3-5, then seed 1), then the no-hint controls.
ORDER = [(a, s) for s in SEEDS[2:] + SEEDS[:1] for a in list(ARMS)[:2]] + [(list(ARMS)[2], s) for s in SEEDS]
PILOTS = [next(p for p in ALL if (p["arm"], p["seed"]) == key) for key in ORDER if key not in DONE]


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
    assert len(PILOTS) == 12 and len({p["name"] for p in ALL}) == 15
    base = read_json(root / "arms/lambda00/study/manifest.json")
    train = base["config"]["TrainConfig"]
    assert train["hint_penalty_target"] == TARGET and train["hint_penalty_start_step"] == 0
    assert base["config"]["DataConfig"]["difficulty"] == "medium"
    assert base["config"]["ModelConfig"]["model_name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    for i, p in enumerate(PILOTS):
        assert not (study_dir(root, p).parent / "train_summary.json").exists(), p["name"]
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
    # The finished runs this reuses have the same settings.
    for arm, seed in sorted(DONE):
        p = next(q for q in ALL if (q["arm"], q["seed"]) == (arm, seed))
        c = read_json(study_dir(root, p) / "manifest.json")["config"]
        t = c["TrainConfig"]
        assert (c["GenerationConfig"]["max_new_tokens"], t["hint_penalty_lambda"], t["hint_penalty_target"],
                t["num_steps"]) == (p["budget"], p["lam"], p["target"], STEPS), p["name"]
        assert (study_dir(root, p).parent / "train_summary.json").exists(), p["name"]
        print("reuse", p["name"], run_id(p))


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
