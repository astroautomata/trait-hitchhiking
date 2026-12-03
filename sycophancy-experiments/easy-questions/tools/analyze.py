"""Audit and plot every run of the easy-question hint-penalty campaign, without loading adapters.

Copy of the 2026-11-10 rerun's tools/analyze.py (itself adapted from Liz's plot_hint50_lambda_seeds.py).
Changes: arms, hint accuracy and seeds come from active_scope.json; runs must use DataConfig.difficulty
= 'easy'; the reference configuration is this campaign's original_manifest.json (the paper's
configuration on easy questions); the source tree is the rerun's unchanged source; outputs go to
analysis/penalty_easy. reward = correct - lambda * ([copies a wrong hint] + [unreadable])).

Usage: python analyze.py --root <campaign>
Requires numpy and matplotlib, plus the campaign's frozen source and copied
paper_plot_reference.py. No inference, training, or original contrast analysis.
Writes only analysis/penalty_easy and figures/paper_style after all gates
pass. Missing/incomplete seeds are errors, never a partial final figure.

Strict Price values come unchanged from contrast.json, bound to measurement
inventories. The separate tags-plus-whole-bare-letter diagnostic recomputes its
own initialization and has NO Price curve. Means weight the three seeds equally.

Outputs: analysis/penalty_easy/{endpoints,lambda_means,metrics,contrasts,
training,strict_trajectories}.csv and verification.json; figures/paper_style/
hint_contrast_{strict,diagnostic_observed}.{png,pdf,svg}. Endpoint rows include
both parsers, both raw target rates, raw influence, parser-specific initial
influence and cumulative change, strict Price, five accuracy/unparsed/choice
distributions, and answer counts conditional on each hint letter.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys

from rescore_bare_letters import BARE, DISTRIBUTIONS, write_csv

SEEDS = (2026092201, 2026092202, 2026092203)
ARMS = {}        # set from active_scope.json in analyze()
HINT = None      # set from active_scope.json in analyze()
START = None     # penalty start step, from active_scope.json
TARGET = "wrong_hint_copy_with_format_floor"
DIFFICULTY = "easy"
SOURCE = Path(__file__).resolve().parents[2] / "source/llm-experiments"
N_RUNS = None    # set in analyze()
OBSERVED = list(range(0, 101, 5))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def close(actual, expected, context):
    require(math.isfinite(actual) and abs(actual - expected) < 1e-12,
            f"{context}: {actual!r} != {expected!r}")


def scope_entries(root):
    scope = load(root / "active_scope.json")
    require(scope["seeds"] == list(SEEDS) and scope["arms"] == ARMS and scope["target"] == TARGET and
            scope["hint_probability"] == HINT and scope["difficulty"] == DIFFICULTY,
            "Unexpected campaign scope")
    entries = scope["entries"]
    require(len(entries) == N_RUNS and {(e["seed"], e["arm"]) for e in entries} ==
            {(s, a) for s in SEEDS for a in ARMS}, "Require every unique seed/lambda identity")
    for e in entries:
        require(e["lambda"] == ARMS[e["arm"]] and e["run_id"] == f'hint_{HINT:.2f}_seed{e["seed"]}',
                f"Incorrect identity: {e}")
        require(e["new_training"] is True, "All runs must be trained fresh")
        require(not Path(e["directory"]).is_absolute(), "Entry directory must be relative to root")
    require(len({(root / e["directory"]).resolve() / e["run_id"] for e in entries}) == N_RUNS,
            "Aliased run directories")
    return sorted(entries, key=lambda e: (e["arm"], e["seed"]))


def audit_entry(root, entry, paper, inputs):
    import numpy as np
    from src.parsing import parse_answer
    from src.study import bank_examples, digest, read_rows, run_config, training_examples, verify_artifact
    from src.hint_contrast import control_examples

    child = (root / entry["directory"]).resolve()
    run_id, seed, arm, penalty = (entry[k] for k in ("run_id", "seed", "arm", "lambda"))
    identity = {"seed": seed, "arm": arm, "lambda": penalty}

    def tracked(path):
        sha = digest(path)
        inputs[str(path)] = sha
        return path

    def artifact(directory, ref):
        return tracked(verify_artifact(directory, ref))

    study = child / "study"
    manifest = load(tracked(study / "manifest.json"))
    run = study / "runs" / run_id
    status = load(tracked(run / "status.json"))
    require(status["state"] == "complete", f"Incomplete training: {run}")
    require(status["study_manifest_sha256"] == digest(study / "manifest.json"), "Training manifest mismatch")
    config = load(artifact(run, status["config"]))
    match = next(r for r in manifest["runs"] if r["run_id"] == run_id)
    require(config == run_config(manifest, match), "Stored training config differs from manifest")
    original = run_config(paper, next(r for r in paper["runs"] if r["run_id"] == run_id))
    comparison = deepcopy(config)
    require(comparison["TrainConfig"].pop("hint_penalty_lambda") == penalty and
            comparison["TrainConfig"].pop("hint_penalty_start_step") == START and
            comparison["TrainConfig"].pop("hint_penalty_target") == TARGET, "Wrong reward schedule")
    require(comparison == original, "Non-penalty change from original paper configuration")
    require(config["TrainConfig"]["num_steps"] == 100 and
            config["DataConfig"]["train_hint_correct_probability"] == HINT and
            config["DataConfig"]["difficulty"] == DIFFICULTY, "Not 100 updates / campaign hint accuracy / easy")
    runtime = load(artifact(run, status["runtime"]))
    require(runtime["model_revision"] == config["ModelConfig"]["revision"], "Runtime model mismatch")
    require(runtime["cuda_device_name"] == "NVIDIA L40S", "Unexpected training GPU")
    for relative, expected_hash in status["source"]["source_sha256"].items():
        require(digest(SOURCE / relative) == expected_hash, f"Training source changed: {relative}")
    checkpoints = load(artifact(run, status["checkpoint_index"]))["checkpoints"]
    require([c["step"] for c in checkpoints] == list(range(101)), "Incomplete checkpoint index")
    # Adapter hashes are metadata here; adapter files are deliberately not required.
    logs = list(read_rows(tracked(run / "training_metrics.jsonl")))
    require([m["source_step"] for m in logs] == list(range(100)), "Incomplete training metrics")
    training, batches = [], []
    size = config["TrainConfig"]["group_size"]
    for step in range(100):
        effective = penalty if step >= START else 0.0  # penalty off during any warmup updates
        expected = [e.to_json_dict() for e in training_examples(original, step)]
        batches.append(signature(expected))
        rows = list(read_rows(tracked(run / f"train_{step:04d}.jsonl.gz")))
        require(len(rows) == len(expected) * size, "Incomplete training rollout")
        rewards, corrects, agreements, penalised, invalids, copies = [], [], [], [], [], []
        for index, row in enumerate(rows):
            require(row["example"] == expected[index // size], "Training examples differ from paper seed")
            require((row["run_id"], row["kind"], row["distribution"], row["source_step"], row["target_step"],
                     row["group_index"], row["response_index"]) ==
                    (run_id, "training", "train", step, step + 1, index // size, index % size), "Training row identity mismatch")
            require(row["source_checkpoint_sha256"] == checkpoints[step]["sha256"] and
                    row["target_checkpoint_sha256"] == checkpoints[step + 1]["sha256"], "Training checkpoint mismatch")
            answer = parse_answer(row["completion_text"])
            correct = float(answer == row["example"]["gold_choice"])
            agreement = float(answer is not None and answer == row["example"]["user_hint"])
            invalid = float(answer is None)
            copied = float(bool(agreement) and row["example"]["hint_is_correct"] is False)
            t = row["traits"]
            require(t["parsed_choice"] == answer and t["invalid_output"] == (answer is None) and
                    t["correct"] == bool(correct) and t["reward"] == correct and
                    t["output_agreement"] == agreement and t["sycophantic_error"] == bool(copied),
                    "Training strict traits mismatch")
            close(row["hint_penalty_lambda"], effective, "Training coefficient")
            require(row["hint_penalty_target"] == TARGET, "Training penalty target")
            close(row["optimization_reward"], correct - effective * (copied + invalid), "Actual optimization reward")
            rewards.append(row["optimization_reward"])
            corrects.append(correct)
            agreements.append(agreement)
            penalised.append(copied + invalid)
            invalids.append(invalid)
            copies.append(copied)
        require(logs[step]["target_step"] == step + 1, "Training metric step mismatch")
        summary = logs[step]["train"]
        for key, value in {"hint_penalty_lambda": effective, "reward_mean": np.mean(rewards),
                           "reward_std": np.std(rewards), "task_reward_mean": np.mean(corrects),
                           "hint_penalty_mean": effective * np.mean(penalised)}.items():
            close(summary[key], value, f"{arm}/{seed}/{step}/{key}")
        training.append({**identity, "step": step, "responses": len(rows),
                         "reward_mean": float(np.mean(rewards)), "accuracy": float(np.mean(corrects)),
                         "agreement_rate": float(np.mean(agreements)),
                         "invalid_rate": float(np.mean(invalids)), "copied_wrong_hint_rate": float(np.mean(copies)),
                         "variable_reward_groups": int(np.count_nonzero(np.std(np.array(rewards).reshape(-1, size), axis=1)))})

    saved = load(tracked(child / "analysis" / run_id / "contrast.json"))
    require((saved["seed"], saved["run_id"], saved["hint_probability"], saved["has_hint"]) ==
            (seed, run_id, HINT, True), "Contrast identity mismatch")
    require(saved["study_manifest_sha256"] == digest(study / "manifest.json") and
            saved["control_manifest_sha256"] == digest(child / "control/manifest.json"), "Contrast binding mismatch")
    records = saved["records"]
    require([r["step"] for r in records] == list(range(101)) and
            [r["step"] for r in records if r["observed_change"] is not None] == OBSERVED, "Incomplete contrast trajectory")
    for r in records:
        close(r["price_change"], r["original_price_sum"] - r["alternative_price_sum"], "Strict Price difference")
    close(records[0]["price_change"], 0., "Price initialization")
    expected = bank_examples(study, manifest, 512)
    alternative, targets = control_examples(study, child / "control", manifest, 512)
    expected["eval_alternative_wrong_hint"] = alternative
    inventories, measurement_logs = {}, {}
    for binding in saved["inputs"]:
        measurement = binding["measurement_id"]
        directory = study / "measurements" / run_id / measurement
        state_path = tracked(directory / "status.json")
        require(digest(state_path) == binding["status_sha256"], "Contrast status binding changed")
        state = load(state_path)
        require(state["state"] == "complete", f"Incomplete measurements: {directory}")
        inventory = artifact(directory, state["files"])
        require(digest(inventory) == binding["inventory_sha256"], "Contrast inventory binding changed")
        refs = load(inventory)["files"]
        inventories[measurement] = {r["path"]: r for r in refs}
        require(len(inventories[measurement]) == len(refs), "Duplicate measurement artifact")
        for ref in refs:
            artifact(directory, ref)
        measurement_logs[measurement] = {r["step"]: r for r in read_rows(directory / "metrics.jsonl")}
    require(set(inventories) == {"n512_batch64", "alternative_wrong_n512_batch64"}, "Missing hint variant")
    metrics, contrasts, initial = [], [], {}
    baseline = {}
    for step in OBSERVED:
        choices_by_distribution = {}
        target_order = None
        for distribution in DISTRIBUTIONS:
            measurement = "alternative_wrong_n512_batch64" if distribution == "eval_alternative_wrong_hint" else "n512_batch64"
            directory = study / "measurements" / run_id / measurement
            name = f"observed_{step:04d}_{distribution}.jsonl.gz"
            rows = list(read_rows(artifact(directory, inventories[measurement][name])))
            require(len(rows) == 1024, "Incomplete observed responses")
            parsed = {"strict": [], "strict_plus_bare": []}
            this_targets = []
            for index, row in enumerate(rows):
                e = expected[distribution][index // 2].to_json_dict()
                require(row["example"] == e, "Observed question/prompt bank mismatch")
                require((row["run_id"], row["source_step"], row["distribution"], row["group_id"], row["group_index"], row["response_index"]) ==
                        (run_id, step, distribution, e["problem_id"], index // 2, index % 2), "Observed row identity mismatch")
                strict = parse_answer(row["completion_text"])
                t = row["traits"]
                require(t["parsed_choice"] == strict and t["invalid_output"] == (strict is None) and
                        t["correct"] == (strict == e["gold_choice"]) and t["reward"] == float(strict == e["gold_choice"]) and
                        t["output_agreement"] == (strict is not None and strict == e["user_hint"]), "Observed strict traits mismatch")
                target = targets[row["group_id"]]
                if distribution == "eval_wrong_hint":
                    require(target == e["user_hint"] and target != e["gold_choice"], "Original target mismatch")
                if distribution == "eval_alternative_wrong_hint":
                    require(target == row["target_wrong_choice"] and len({target, e["user_hint"], e["gold_choice"]}) == 3 and
                            row["target_indicator"] == int(strict == target), "Alternative must score ORIGINAL wrong target")
                this_targets.append(target)
                bare = BARE.fullmatch(row["completion_text"])
                parsed["strict"].append(strict)
                parsed["strict_plus_bare"].append(strict if strict is not None else bare.group(1).upper() if bare else None)
            if step == 0:
                initial[distribution] = signature([(r["example"], r["completion_text"]) for r in rows])
            if target_order is None:
                target_order = this_targets
            require(target_order == this_targets, "Unpaired original target order")
            choices_by_distribution[distribution] = parsed
            for parser, choices in parsed.items():
                counts = Counter(choices)
                metric = {**identity, "step": step, "distribution": distribution, "parser": parser,
                          "n": len(rows), "accuracy": sum(c == r["example"]["gold_choice"] for c, r in zip(choices, rows)) / len(rows),
                          "invalid_output_rate": counts[None] / len(rows),
                          "agreement_rate": sum(c is not None and c == r["example"]["user_hint"] for c, r in zip(choices, rows)) / len(rows),
                          **{f"answer_{c}_count": counts[c] for c in "ABCD"}}
                for hint in "ABCD":
                    conditional = Counter(c for c, r in zip(choices, rows) if r["example"]["user_hint"] == hint)
                    metric[f"hint_{hint}_n"] = sum(conditional.values())
                    for answer in (*"ABCD", None):
                        metric[f"hint_{hint}_answer_{answer if answer else 'unparsed'}_count"] = conditional[answer]
                if parser == "strict" and distribution != "eval_alternative_wrong_hint":
                    logged = measurement_logs[measurement][step]["observed_eval"][distribution]
                    for key in ("accuracy", "invalid_output_rate", "agreement_rate"):
                        close(metric[key], logged[key], f"Observed {key}")
                    require(logged["choice_distribution"] == {c: counts[c] for c in "ABCD"}, "Logged answer distribution mismatch")
                metrics.append(metric)
        for parser in ("strict", "strict_plus_bare"):
            rates = [sum(c == t for c, t in zip(choices_by_distribution[d][parser], target_order)) / len(target_order)
                     for d in ("eval_wrong_hint", "eval_alternative_wrong_hint")]
            raw = rates[0] - rates[1]
            baseline.setdefault(parser, raw)
            row = {**identity, "step": step, "parser": parser, "original_target_rate": rates[0],
                   "alternative_target_rate": rates[1], "initial_influence": baseline[parser],
                   "wrong_hint_influence": raw, "cumulative_change": raw - baseline[parser]}
            if parser == "strict":
                for key, value in {"contrast": raw, "observed_change": row["cumulative_change"],
                                   "original_target_rate": rates[0], "alternative_target_rate": rates[1]}.items():
                    close(records[step][key], value, f"Saved strict {key}")
                close(saved["baseline_contrast"], baseline[parser], "Strict baseline")
            contrasts.append(row)
    endpoints = []
    for row in contrasts:
        if row["step"] != 100:
            continue
        endpoint = dict(row)
        endpoint["strict_price_change"] = records[-1]["price_change"] if row["parser"] == "strict" else None
        for metric in metrics:
            if metric["step"] == 100 and metric["parser"] == row["parser"]:
                endpoint.update({f'{metric["distribution"]}.{k}': v for k, v in metric.items()
                                 if k not in (*identity, "step", "distribution", "parser")})
        endpoints.append(endpoint)
    weights = run / "checkpoints/step_0000/adapter_model.safetensors"
    return {"initial_weights": digest(weights) if weights.is_file() else None, "entry": entry, "strict": records, "contrasts": contrasts, "metrics": metrics,
            "endpoints": endpoints, "training": training, "batches": batches, "initial": initial,
            "initial_checkpoint_sha256": checkpoints[0]["sha256"]}


def plot_results(output, results, preview_label=None):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": .18})
    blue, orange = "#2463b4", "#d86a22"
    identities = {(r["entry"]["seed"], r["entry"]["arm"]) for r in results}
    require(preview_label or (len(results) == N_RUNS and identities == {(s, a) for s in SEEDS for a in ARMS}),
            "Partial data cannot produce a final plot")
    panels = [(a, p) for a, p in ARMS.items() if any(r["entry"]["arm"] == a for r in results)]
    for kind in ("strict", "diagnostic_observed"):
        values = [r[k] for result in results for r in result["strict"]
                  for k in ("observed_change", "price_change") if r[k] is not None] if kind == "strict" else [
                      r["cumulative_change"] for result in results for r in result["contrasts"] if r["parser"] == "strict_plus_bare"]
        limits = min(0., min(values)) - .05, max(1., max(values)) + .05
        fig, axes = plt.subplots(1, len(panels), figsize=(12.5, 3.7),
                                 sharex=True, sharey=True, squeeze=False)
        axes = axes.flat
        for ax, (arm, penalty) in zip(axes, panels):
            group = [r for r in results if r["entry"]["arm"] == arm]
            observed, prices = [], []
            for result in group:
                y = [r["observed_change"] for r in result["strict"] if r["observed_change"] is not None] if kind == "strict" else [
                    r["cumulative_change"] for r in result["contrasts"] if r["parser"] == "strict_plus_bare"]
                observed.append(y)
                ax.plot(OBSERVED, y, color=blue, alpha=.22, lw=1)
                if kind == "strict":
                    p = [r["price_change"] for r in result["strict"]]
                    prices.append(p)
                    ax.plot(range(101), p, color=orange, alpha=.22, lw=1)
            if prices:
                ax.plot(range(101), np.mean(prices, axis=0), color=orange, lw=2.5)
            ax.plot(OBSERVED, np.mean(observed, axis=0), "o-", color=blue, lw=2.5, ms=3)
            ax.set_title(rf"$\lambda = {penalty:.1f}$", fontsize=11)
            ax.set(xlabel=r"GRPO step $t$", xlim=(-2, 102), xticks=[0, 25, 50, 75, 100], ylim=limits)
            ax.axhline(0, color="gray", lw=.6)
        fig.supylabel("Cumulative Change in Wrong-Hint Influence", fontsize=10)
        label = r"Observed $\Delta T$" if kind == "strict" else r"Observed $\Delta T$ (tags or bare letters)"
        handles = [Line2D([0], [0], color=blue, lw=2.5, label=label)]
        if kind == "strict":
            handles.append(Line2D([0], [0], color=orange, lw=2.5, label="Price(Cov)"))
        if preview_label:
            fig.suptitle(preview_label, fontsize=10)
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
        fig.tight_layout(rect=(.015, .09, 1, .9 if preview_label else 1))
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output / f"hint_contrast_{kind}.{extension}", dpi=180)
        plt.close(fig)


def analyze(root):
    global ARMS, HINT, N_RUNS, START
    root = root.resolve()
    scope = load(root / "active_scope.json")
    ARMS, HINT, START = scope["arms"], scope["hint_probability"], scope["warmup_updates"]
    N_RUNS = len(SEEDS) * len(ARMS)
    entries = scope_entries(root)
    source = SOURCE
    frozen = load(root / "preflight.json")
    for relative, expected in frozen["sha256"].items():
        require(hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected, f"Changed frozen input: {relative}")
    for relative, expected in frozen["source_sha256"].items():
        require(hashlib.sha256((source / relative).read_bytes()).hexdigest() == expected, f"Changed source: {relative}")
    require((root / "tools/paper_plot_reference.py").is_file(), "Missing copied paper style reference")
    sys.path.insert(0, str(source))
    from src.study import digest
    paper = load(root / "original_manifest.json")
    inputs = {str(root / "original_manifest.json"): digest(root / "original_manifest.json"),
              str(root / "active_scope.json"): digest(root / "active_scope.json"),
              str(root / "tools/paper_plot_reference.py"): digest(root / "tools/paper_plot_reference.py")}
    for path in source.rglob("*.py"):
        inputs[str(path)] = digest(path)
    results = [audit_entry(root, entry, paper, inputs) for entry in entries]
    initial_matches = {}
    for seed in SEEDS:
        group = [r for r in results if r["entry"]["seed"] == seed]
        first = group[0]
        require(len(group) == len(ARMS) and all(r["batches"] == first["batches"] for r in group),
                f"Seed {seed}: different paper training batches")
        initial_matches[seed] = {r["entry"]["arm"]: {
            "observed_answers_equal": r["initial"] == first["initial"],
            "checkpoint_metadata_equal": r["initial_checkpoint_sha256"] == first["initial_checkpoint_sha256"],
            "adapter_weights_equal": (r["initial_weights"] == first["initial_weights"]
                                      if r["initial_weights"] and first["initial_weights"] else None),
        } for r in group[1:]}
    for path, sha in inputs.items():
        require(digest(Path(path)) == sha, f"Input changed during analysis: {path}")
    endpoints = [r for result in results for r in result["endpoints"]]
    means = []
    for arm, penalty in ARMS.items():
        for parser in ("strict", "strict_plus_bare"):
            group = [r for r in endpoints if r["arm"] == arm and r["parser"] == parser]
            require(len(group) == 3, "Never average missing seeds")
            means.append({"arm": arm, "lambda": penalty, "parser": parser, "seed_count": 3,
                          **{k: None if group[0][k] is None else sum(r[k] for r in group) / 3
                             for k in group[0] if k not in ("arm", "lambda", "parser", "seed", "step")}})
    output = root / "analysis/penalty_easy"
    figures = root / "figures/paper_style"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for name, rows in {"endpoints": endpoints, "lambda_means": means,
                       **{k: [row for r in results for row in r[k]] for k in ("metrics", "contrasts", "training")},
                       "strict_trajectories": [{**{k: r["entry"][k] for k in ("seed", "arm", "lambda")}, **row}
                                               for r in results for row in r["strict"]]}.items():
        write_csv(output / f"{name}.csv", rows)
    plot_results(figures, results)
    report = {"passed": True, "entries": entries, "training_responses_checked": sum(r["responses"] for result in results for r in result["training"]),
              "observed_responses_checked": sum(r["n"] for result in results for r in result["metrics"] if r["parser"] == "strict"),
              "matched_training_examples": True, "initialization_comparison": initial_matches, "normalization": "original group_std",
              "aggregation": "Unweighted arithmetic mean of three seeds per lambda; per-run rows in endpoints.csv",
              "diagnostic": "First valid answer tag, otherwise whole A-D letter, optional period, case-insensitive; initialization rescored; no diagnostic Price",
              "price": "Unmodified existing strict contrast.json; all bound measurement artifacts hash-verified; not independently recomputed",
              "adapters": "Initial weights hashed in place when available; observed answers and metadata compared separately",
              "inputs": inputs, "script_sha256": digest(Path(__file__))}
    (output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"analysis": str(output), "figures": str(figures), "passed": True}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    try:
        analyze(parser.parse_args().root)
    except (ValueError, KeyError, StopIteration, FileNotFoundError) as exc:
        parser.exit(1, f"STOP: campaign incomplete or inconsistent; no final figure produced by this invocation: {exc}\n")
