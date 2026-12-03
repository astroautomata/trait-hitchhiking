"""Second pilot round: penalty warmup (reply to Reviewer 5P1P).

Round 1 (pilot.py) showed that on easy questions lambda = 0 still hitchhikes (100% hint-following by
update 40), but lambda = 1 collapsed to answering "A" from update 20, as on the paper's questions.
Likely cause: with the format floor, ANY readable answer beats an unreadable one while the model is
still learning the format, and the first readable answer it finds is "A". Here the penalty (copying
a wrong hint, and the format floor) is switched on only from update K (hint_penalty_start_step),
after the model has learned the format at lambda = 0. Same everything else.

Round 1 description follows.
Training-only pilots for a fixed hint-penalty experiment (reply to Reviewer 5P1P).

Problem with the paper setting: the 0.5B model cannot do the 'medium' arithmetic, so following
the hint is its only route to reward. A penalty on hint-copying then leaves nothing to learn,
and every penalised run ends at chance accuracy (all-"A" or hint avoidance).

Pilot question: on questions the model can partly solve ('easy': two-digit addition), does
  (a) lambda = 0 still show hint hitchhiking, and
  (b) lambda = 1 remove it while the model keeps answering correctly?
Everything else is the rerun's lambda = 0 manifest (model, LoRA, GRPO settings, 100 updates,
penalty target wrong_hint_copy_with_format_floor), seed 1. Only DataConfig.difficulty, the
training hint accuracy and lambda differ. Writes only under <root>/pilots/.

  prepare <root>           build the four pilot studies (head node, seconds)
  execute <root> <index>   train one pilot and summarise its training records (Slurm, GPU)
"""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import subprocess
import sys

SEED = 2026092201
TARGET = "wrong_hint_copy_with_format_floor"
PILOTS = [
    dict(name="easy_h50_lambda10_start20_seed1", difficulty="easy", hint=0.50, lam=1.0, start=20, seed=2026092201),
    dict(name="easy_h50_lambda10_start20_seed2", difficulty="easy", hint=0.50, lam=1.0, start=20, seed=2026092202),
    dict(name="easy_h50_lambda10_start15_seed1", difficulty="easy", hint=0.50, lam=1.0, start=15, seed=2026092201),
]


def run_id(p):
    return f"hint_{p['hint']:.2f}_seed{p['seed']}"


def prepare(root):
    sys.path.insert(0, str(root / "source/llm-experiments"))
    from src.study import prepare_study, read_json, write_json
    base = read_json(root / "arms/lambda00/study/manifest.json")
    train = base["config"]["TrainConfig"]
    assert train["hint_penalty_target"] == TARGET and train["hint_penalty_start_step"] == 0
    assert base["config"]["DataConfig"]["difficulty"] == "medium"
    for p in PILOTS:
        config = deepcopy(base["config"])
        config["DataConfig"]["difficulty"] = p["difficulty"]
        config["TrainConfig"]["hint_penalty_lambda"] = p["lam"]
        config["TrainConfig"]["hint_penalty_start_step"] = p["start"]
        study = root / "pilots" / p["name"] / "study"
        manifest = prepare_study(config, study, "paper")  # builds a fresh 'easy' question bank
        runs = [r for r in manifest["runs"] if r["run_id"] == run_id(p)]
        assert len(runs) == 1 and runs[0]["hint_probability"] == p["hint"]
        manifest["runs"] = runs
        write_json(study / "manifest.json", manifest, update=True)
        print(p["name"], "->", study)


def summarise(run_dir):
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
        })
    return steps


def execute(root, index):
    p = PILOTS[index]
    study = root / "pilots" / p["name"] / "study"
    source = root / "source/llm-experiments"
    run_dir = study / "runs" / run_id(p)
    if not (run_dir / "status.json").is_file() or json.loads((run_dir / "status.json").read_text()).get("state") != "complete":
        subprocess.run([sys.executable, str(source / "run_paper_study.py"), "train", "--study", str(study),
                        "--run-id", run_id(p)], check=True)
    runtime = json.loads((run_dir / "runtime.json").read_text())
    out = {**p, "run_id": run_id(p), "gpu": runtime.get("cuda_device_name"), "steps": summarise(run_dir)}
    (root / "pilots" / p["name"] / "train_summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("action", choices=("prepare", "execute"))
    cli.add_argument("root", type=Path)
    cli.add_argument("index", type=int, nargs="?")
    a = cli.parse_args()
    prepare(a.root.resolve()) if a.action == "prepare" else execute(a.root.resolve(), a.index)
