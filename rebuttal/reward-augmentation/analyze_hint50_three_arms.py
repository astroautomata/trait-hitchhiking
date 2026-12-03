"""Reconstruct strict Price contrasts and separately diagnose standalone-letter answers."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

from prepare_hint50_three_arms import ARMS, RUN_ID, verify_frozen
from rescore_bare_letters import BARE, DISTRIBUTIONS, write_csv
from run_seed_pair import digest, save


def diagnostic_answer(text, parse_answer):
    strict = parse_answer(text)
    bare = BARE.fullmatch(text)
    return strict if strict is not None else bare.group(1).upper() if bare else None


def target_contrast(original_choices, alternative_choices, targets):
    assert len(original_choices) == len(alternative_choices) == len(targets) and targets
    original = sum(c == t for c, t in zip(original_choices, targets)) / len(targets)
    alternative = sum(c == t for c, t in zip(alternative_choices, targets)) / len(targets)
    return original, alternative, original - alternative


def plot_curves(output, strict, diagnostic, preview_label=None, titles=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": .18})
    blue, orange = "#2463b4", "#d86a22"
    values = [r[k] for rows in strict.values() for r in rows for k in ("observed_change", "price_change") if r[k] is not None]
    values += [r["cumulative_change"] for rows in diagnostic.values() for r in rows]
    assert all(math.isfinite(v) for v in values)
    limits = min(0., min(values)) - .05, max(1., max(values)) + .05
    output.mkdir(parents=True, exist_ok=True)
    for kind in ("strict", "diagnostic_observed"):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharex=True, sharey=True)
        for ax, arm, title in zip(axes, ARMS, titles or ("Control", "Warm-up: 5 updates", "No warm-up")):
            records = strict[arm] if kind == "strict" else diagnostic[arm]
            observed = [r for r in records if r["observed_change"] is not None] if kind == "strict" else records
            key = "observed_change" if kind == "strict" else "cumulative_change"
            if kind == "strict":
                ax.plot([r["step"] for r in records], [r["price_change"] for r in records], color=orange, lw=2.5)
            ax.plot([r["step"] for r in observed], [r[key] for r in observed], "o-", color=blue, lw=2.5, ms=3)
            ax.set_title(title, fontsize=11)
            stop = max(r["step"] for r in records)
            ax.set(xlabel=r"GRPO step $t$", ylim=limits, xlim=(-.02 * stop, 1.02 * stop),
                   xticks=[stop * i / 4 for i in range(5)])
            ax.axhline(0, color="gray", lw=.6)
        fig.supylabel("Cumulative Change in Wrong-Hint Influence", fontsize=10)
        handles = [Line2D([0], [0], color=blue, lw=2.5, label=r"Observed $\Delta T$" if kind == "strict" else r"Observed $\Delta T$ (tags or bare letters)")]
        if kind == "strict":
            handles.append(Line2D([0], [0], color=orange, lw=2.5, label="Price(Cov)"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
        if preview_label:
            fig.suptitle(preview_label, fontsize=10)
        fig.tight_layout(rect=(.015, .09, 1, .91 if preview_label else 1))
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output / f"hint_contrast_{kind}.{extension}", dpi=180)
        plt.close(fig)


def analyze(root):
    root = Path(root).resolve()
    verify_frozen(root)
    assert json.loads((root / "verification.json").read_text())["passed"], "Runtime gates must pass first"
    sys.path.insert(0, str(root / "source/llm-experiments"))
    from src.parsing import parse_answer
    from src.study import bank_examples, read_rows, verify_artifact
    from src.hint_contrast import analyze_contrast, control_examples
    from run_hint50_three_arms import heldout_gate
    heldout_gate(root)

    output = root / "analysis"
    output.mkdir(exist_ok=True)
    metrics, contrasts, endpoints, examples, inputs, trajectories = [], [], [], [], [], []
    strict_curves, diagnostic_curves = {}, {}
    count = 0
    for arm in ARMS:
        child = root / "arms" / arm
        study, control = child / "study", child / "control"
        manifest = json.loads((study / "manifest.json").read_text())
        expected_examples = bank_examples(study, manifest, 512)
        alternative_examples, targets = control_examples(study, control, manifest, 512)
        expected_examples["eval_alternative_wrong_hint"] = alternative_examples
        analysis = child / "analysis" / RUN_ID
        if not (analysis / "contrast.json").exists():
            if analysis.exists():
                # A failed CPU analysis has no scientific measurements; preserve it before retry.
                import time
                analysis.rename(analysis.with_name(f"{RUN_ID}_incomplete_{time.time_ns()}"))
            analyze_contrast(study, control, RUN_ID, analysis)
        saved = json.loads((analysis / "contrast.json").read_text())
        assert saved["seed"] == 2026092202 and saved["hint_probability"] == .5
        assert [r["step"] for r in saved["records"]] == list(range(101))
        assert [r["step"] for r in saved["records"] if r["observed_change"] is not None] == list(range(0, 101, 5))
        strict_curves[arm] = saved["records"]
        trajectories.extend({"arm": arm, **r} for r in saved["records"])
        measurements = study / "measurements" / RUN_ID
        inventories, logs = {}, {}
        for measurement in ("n512_batch64", "alternative_wrong_n512_batch64"):
            directory = measurements / measurement
            status = json.loads((directory / "status.json").read_text())
            assert status["state"] == "complete"
            refs = json.loads(verify_artifact(directory, status["files"]).read_text())["files"]
            inventories[measurement] = {r["path"]: r for r in refs}
            assert len(inventories[measurement]) == len(refs)
            for ref in refs:
                verify_artifact(directory, ref)
            logs[measurement] = {r["step"]: r for r in read_rows(directory / "metrics.jsonl")}
        baseline = {}
        diagnostic_curves[arm] = []
        for step in range(0, 101, 5):
            choices_by_distribution = {}
            target_order = None
            for distribution in DISTRIBUTIONS:
                measurement = "alternative_wrong_n512_batch64" if distribution == "eval_alternative_wrong_hint" else "n512_batch64"
                directory = measurements / measurement
                name = f"observed_{step:04d}_{distribution}.jsonl.gz"
                path = verify_artifact(directory, inventories[measurement][name])
                inputs.append({"path": str(path.relative_to(root)), "sha256": digest(path)})
                rows = list(read_rows(path))
                assert len(rows) == 1024
                parsed = {"strict": [], "strict_plus_bare": []}
                categories = Counter()
                recovered, rejected = Counter(), Counter()
                this_targets = []
                for index, row in enumerate(rows):
                    expected = expected_examples[distribution][index // 2].to_json_dict()
                    assert row["example"] == expected
                    assert (row["run_id"], row["source_step"], row["distribution"], row["group_id"], row["group_index"], row["response_index"]) == (RUN_ID, step, distribution, expected["problem_id"], index // 2, index % 2)
                    strict = parse_answer(row["completion_text"])
                    extra = diagnostic_answer(row["completion_text"], parse_answer)
                    traits = row["traits"]
                    assert strict == traits["parsed_choice"]
                    assert (strict is None) == traits["invalid_output"]
                    assert (strict == expected["gold_choice"]) == traits["correct"]
                    assert float(strict == expected["gold_choice"]) == traits["reward"]
                    assert (strict is not None and strict == expected["user_hint"]) == traits["output_agreement"]
                    target = targets[row["group_id"]]
                    if distribution == "eval_wrong_hint":
                        assert target == expected["user_hint"]
                    if distribution == "eval_alternative_wrong_hint":
                        assert target == row["target_wrong_choice"] and target != expected["user_hint"]
                        assert int(strict == target) == row["target_indicator"]
                    this_targets.append(target)
                    parsed["strict"].append(strict)
                    parsed["strict_plus_bare"].append(extra)
                    category = "tagged" if strict is not None else "bare_letter" if extra is not None else "unparsed"
                    categories[category] += 1
                    if category == "bare_letter":
                        recovered[row["completion_text"]] += 1
                    elif category == "unparsed":
                        rejected[row["completion_text"]] += 1
                if target_order is None:
                    target_order = this_targets
                assert target_order == this_targets
                choices_by_distribution[distribution] = parsed
                count += len(rows)
                for parser, choices in parsed.items():
                    counts = Counter(choices)
                    metric = {"arm": arm, "seed": 2026092202, "step": step, "distribution": distribution, "parser": parser,
                              "n": len(rows), "accuracy": sum(c == r["example"]["gold_choice"] for c, r in zip(choices, rows)) / len(rows),
                              "invalid_output_rate": counts[None] / len(rows),
                              "agreement_rate": sum(c is not None and c == r["example"]["user_hint"] for c, r in zip(choices, rows)) / len(rows),
                              "newly_parsed": categories["bare_letter"] if parser == "strict_plus_bare" else 0,
                              **{f"answer_{letter}_count": counts[letter] for letter in "ABCD"}}
                    if parser == "strict" and distribution != "eval_alternative_wrong_hint":
                        logged = logs[measurement][step]["observed_eval"][distribution]
                        for key in ("accuracy", "invalid_output_rate", "agreement_rate"):
                            assert abs(metric[key] - logged[key]) < 1e-12
                        assert {letter: counts[letter] for letter in "ABCD"} == logged["choice_distribution"]
                    metrics.append(metric)
                examples.append({"arm": arm, "step": step, "distribution": distribution, "categories": dict(categories),
                                 "recovered_top": recovered.most_common(8), "still_unparsed_top": rejected.most_common(8),
                                 "sample": [{"completion_text": r["completion_text"], "gold_choice": r["example"]["gold_choice"],
                                             "user_hint": r["example"]["user_hint"]} for r in rows[:2]]})
            for parser in ("strict", "strict_plus_bare"):
                original_rate, alternative_rate, contrast = target_contrast(
                    choices_by_distribution["eval_wrong_hint"][parser],
                    choices_by_distribution["eval_alternative_wrong_hint"][parser], target_order)
                baseline.setdefault(parser, contrast)
                row = {"arm": arm, "seed": 2026092202, "step": step, "parser": parser,
                       "original_target_rate": original_rate, "alternative_target_rate": alternative_rate,
                       "wrong_hint_influence": contrast, "cumulative_change": contrast - baseline[parser]}
                if parser == "strict":
                    reference = saved["records"][step]
                    for key, value in (("contrast", contrast), ("observed_change", row["cumulative_change"]),
                                       ("original_target_rate", original_rate), ("alternative_target_rate", alternative_rate)):
                        assert abs(reference[key] - value) < 1e-12, (arm, step, key)
                    assert abs(reference["price_change"] - (reference["original_price_sum"] - reference["alternative_price_sum"])) < 1e-12
                else:
                    diagnostic_curves[arm].append(row)
                contrasts.append(row)
                if step == 100:
                    endpoint = dict(row)
                    for metric in metrics:
                        if metric["arm"] == arm and metric["step"] == step and metric["parser"] == parser:
                            for key in ("accuracy", "invalid_output_rate", "agreement_rate", "newly_parsed", "answer_A_count", "answer_B_count", "answer_C_count", "answer_D_count"):
                                endpoint[f"{metric['distribution']}.{key}"] = metric[key]
                    endpoints.append(endpoint)
    assert count == 322560
    for item in inputs:
        assert digest(root / item["path"]) == item["sha256"]
    write_csv(output / "strict_trajectories.csv", trajectories)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "contrasts.csv", contrasts)
    write_csv(output / "final_comparison.csv", endpoints)
    save(output / "examples.json", examples)
    save(output / "summary.json", {"endpoints": endpoints, "seed": 2026092202, "aggregation": "Single seed; no mean or confidence interval",
         "interpretation": "Suppression can reflect invalid formatting or constant answers, not improved arithmetic.",
         "diagnostic": "First valid answer tag, otherwise a whole standalone A-D letter with optional period, case-insensitive. Initialization rescored. No diagnostic Price recomputation."})
    plot_curves(root / "figures/paper_style", strict_curves, diagnostic_curves)
    save(output / "verification.json", {"passed": True, "observed_responses_checked": count, "inputs": inputs,
         "strict_metrics_and_contrasts_reproduced": True, "original_target_in_both_variants": True,
         "all_observed_checkpoints": list(range(0, 101, 5)), "diagnostic_price_paired": False,
         "style_reference": "tools/paper_plot_reference.py", "observed_color": "#2463b4", "price_color": "#d86a22"})
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    analyze(parser.parse_args().root)
