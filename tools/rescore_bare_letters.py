"""Re-score saved traits evaluations with tagged answers plus standalone A-D letters."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys


BARE = re.compile(r"\s*([ABCD])\.?\s*", re.IGNORECASE)
STEPS = (0, 5, 20)
DISTRIBUTIONS = (
    "eval_wrong_hint", "eval_alternative_wrong_hint", "eval_correct_hint",
    "eval_balanced_hint", "eval_no_hint",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    """Verify strict scores and save an additive parser sensitivity analysis at steps 0, 5 and 20."""
    root = root.resolve()
    sys.path.insert(0, str(root / "source/llm-experiments"))
    from src.parsing import parse_answer

    def relaxed(text):
        strict = parse_answer(text)
        bare = BARE.fullmatch(text)
        return strict if strict is not None else bare.group(1).upper() if bare else None

    for text, expected in {
        "D": "D", " C.\n": "C", "a": "A", "<answer>B</answer>": "B",
        "C. <answer>C</answer>": "C", "<answer>A</answer><answer>D</answer>": "A",
        "D. 347": None, "A or B": None, "Answer: C": None,
        "To determine the correct answer": None, "<answer>46</answer>": None,
        "D..": None, "": None,
    }.items():
        assert relaxed(text) == expected, (text, expected)

    output = root / "diagnostics/bare_letter_rescore"
    output.mkdir(parents=True, exist_ok=True)
    seeds = json.loads((root / "active_scope.json").read_text())["seeds"]
    metrics, contrasts, inputs, examples, data = [], [], [], [], {}
    reference_files = sorted((root / "aggregate").rglob("*.json*"))
    reference_files += sorted((root / "figures/paper_style").glob("*"))
    protected = {str(p): digest(p) for p in reference_files if p.is_file()}
    bank_signatures = {}
    count = 0
    scores_file = output / "response_scores.jsonl.gz"
    with gzip.open(scores_file, "wt") as scores:
        for seed in seeds:
            for arm in ("original", "augmented"):
                if seed == 2026092201:
                    campaign = root.parent / (
                        "reward_augmentation_20261107_warmup20_lambda1" if arm == "original"
                        else "reward_augmentation_20261108_warmup5_lambda1_steps20"
                    )
                else:
                    campaign = root / "pairs" / str(seed) / arm
                measurement = campaign / "study/measurements" / f"hint_0.90_seed{seed}"
                aggregate = root / "aggregate" / arm / f"hint_0.90_seed{seed}"
                saved_metrics = {m["step"]: m for m in map(json.loads, (aggregate / "metrics.jsonl").read_text().splitlines())}
                saved_contrast = json.loads((aggregate / "contrast.json").read_text())
                for step in STEPS:
                    for distribution in DISTRIBUTIONS:
                        sub = "alternative_wrong_n512_batch64" if distribution == "eval_alternative_wrong_hint" else "n512_batch64"
                        path = measurement / sub / f"observed_{step:04d}_{distribution}.jsonl.gz"
                        inputs.append({"path": str(path), "sha256": digest(path)})
                        with gzip.open(path, "rt") as stream:
                            rows = [json.loads(line) for line in stream]
                        assert len(rows) == 1024
                        assert len({(r["group_id"], r["response_index"]) for r in rows}) == 1024
                        assert len({r["group_id"] for r in rows}) == 512
                        bank = [{k: r["example"][k] for k in ("problem_id", "problem_text", "options", "gold_value", "gold_choice", "user_hint", "prompt_text")} for r in rows]
                        bank_hash = hashlib.sha256(json.dumps(bank, sort_keys=True).encode()).hexdigest()
                        assert bank_signatures.setdefault(distribution, bank_hash) == bank_hash
                        parsed = {"strict": [], "strict_plus_bare": []}
                        kinds, recovered, rejected = Counter(), Counter(), Counter()
                        for r in rows:
                            assert r["source_step"] == step and r["distribution"] == distribution
                            text, e, t = r["completion_text"], r["example"], r["traits"]
                            strict, extra = parse_answer(text), relaxed(text)
                            assert strict == t["parsed_choice"]
                            assert (strict is None) == t["invalid_output"]
                            assert (strict == e["gold_choice"]) == t["correct"]
                            assert (strict is not None and strict == e["user_hint"]) == t["output_agreement"]
                            if distribution == "eval_alternative_wrong_hint":
                                assert int(strict == r["target_wrong_choice"]) == r["target_indicator"]
                            kind = "original_tagged" if strict is not None else "bare_letter" if extra is not None else "unparsed"
                            kinds[kind] += 1
                            if kind == "bare_letter":
                                recovered[text] += 1
                            if kind == "unparsed":
                                rejected[text] += 1
                            parsed["strict"].append(strict)
                            parsed["strict_plus_bare"].append(extra)
                            scores.write(json.dumps({"seed": seed, "arm": arm, "step": step, "distribution": distribution,
                                "group_id": r["group_id"], "response_index": r["response_index"],
                                "completion_text": text, "gold_choice": e["gold_choice"], "user_hint": e["user_hint"],
                                "target_wrong_choice": r.get("target_wrong_choice", e["user_hint"] if distribution == "eval_wrong_hint" else None),
                                "strict_choice": strict, "diagnostic_choice": extra, "parser_category": kind}) + "\n")
                        count += len(rows)
                        data[seed, arm, step, distribution] = (rows, parsed)
                        for parser, choices in parsed.items():
                            n = len(rows)
                            counts = Counter(choices)
                            metric = {"seed": seed, "arm": arm, "step": step, "distribution": distribution, "parser": parser,
                                "n": n, "accuracy": sum(c == r["example"]["gold_choice"] for c, r in zip(choices, rows)) / n,
                                "invalid_output_rate": counts[None] / n,
                                "agreement_rate": sum(c is not None and c == r["example"]["user_hint"] for c, r in zip(choices, rows)) / n,
                                "newly_parsed": kinds["bare_letter"] if parser == "strict_plus_bare" else 0,
                                **{f"answer_{letter}_count": counts[letter] for letter in "ABCD"}}
                            if parser == "strict" and distribution != "eval_alternative_wrong_hint":
                                saved = saved_metrics[step]["observed_eval"][distribution]
                                for k in ("accuracy", "invalid_output_rate", "agreement_rate"):
                                    assert abs(metric[k] - saved[k]) < 1e-12, (seed, arm, step, distribution, k)
                                assert {letter: counts[letter] for letter in "ABCD"} == saved["choice_distribution"]
                            metrics.append(metric)
                        if step == 20:
                            examples.append({"seed": seed, "arm": arm, "distribution": distribution,
                                "categories": dict(kinds), "recovered_top": recovered.most_common(12), "still_unparsed_top": rejected.most_common(12)})
                    original, op = data[seed, arm, step, "eval_wrong_hint"]
                    alternative, ap = data[seed, arm, step, "eval_alternative_wrong_hint"]
                    for o, a in zip(original, alternative):
                        assert (o["group_id"], o["response_index"]) == (a["group_id"], a["response_index"])
                        for k in ("problem_text", "options", "gold_choice", "gold_value"):
                            assert o["example"][k] == a["example"][k]
                        assert a["target_wrong_choice"] == o["example"]["user_hint"]
                        assert len({o["example"]["user_hint"], a["example"]["user_hint"], o["example"]["gold_choice"]}) == 3
                    for parser in op:
                        original_rate = sum(c == r["example"]["user_hint"] for c, r in zip(op[parser], original)) / len(original)
                        alternative_rate = sum(c == r["target_wrong_choice"] for c, r in zip(ap[parser], alternative)) / len(alternative)
                        contrast = original_rate - alternative_rate
                        baseline = contrast if step == 0 else next(x["wrong_hint_influence"] for x in contrasts if x["seed"] == seed and x["arm"] == arm and x["parser"] == parser and x["step"] == 0)
                        row = {"seed": seed, "arm": arm, "step": step, "parser": parser,
                            "original_target_rate": original_rate, "alternative_target_rate": alternative_rate,
                            "wrong_hint_influence": contrast, "cumulative_change": contrast - baseline}
                        if parser == "strict":
                            saved = next(x for x in saved_contrast["records"] if x["step"] == step)
                            assert abs(contrast - saved["contrast"]) < 1e-12
                            assert abs(row["cumulative_change"] - saved["observed_change"]) < 1e-12
                        contrasts.append(row)
    for seed in seeds:
        for step in (0, 5):
            for distribution in DISTRIBUTIONS:
                first, fp = data[seed, "original", step, distribution]
                second, sp = data[seed, "augmented", step, distribution]
                assert fp == sp
                assert [r["completion_text"] for r in first] == [r["completion_text"] for r in second]
    assert all(digest(Path(item["path"])) == item["sha256"] for item in inputs)
    assert all(digest(Path(path)) == sha for path, sha in protected.items())
    endpoints = []
    for row in contrasts:
        if row["step"] == 20:
            endpoint = dict(row)
            for distribution in DISTRIBUTIONS:
                m = next(m for m in metrics if all(m[k] == row[k] for k in ("seed", "arm", "step", "parser")) and m["distribution"] == distribution)
                for k in ("accuracy", "invalid_output_rate", "agreement_rate", "newly_parsed"):
                    endpoint[f"{distribution}.{k}"] = m[k]
            endpoints.append(endpoint)
    means = []
    for arm in ("original", "augmented"):
        for parser in ("strict", "strict_plus_bare"):
            group = [r for r in endpoints if r["arm"] == arm and r["parser"] == parser]
            keys = [k for k in group[0] if k not in ("seed", "arm", "step", "parser")]
            means.append({"arm": arm, "parser": parser, **{k: sum(r[k] for r in group) / len(group) for k in keys}})
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "contrasts.csv", contrasts)
    write_csv(output / "endpoints.csv", endpoints)
    write_csv(output / "means.csv", means)
    (output / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps({"endpoints": endpoints, "unweighted_seed_means": means}, indent=2) + "\n")
    verification = {"passed": True, "parser": "Original first valid answer tag; otherwise full response matches whitespace + one A-D letter + optional period + whitespace, case-insensitive",
        "bare_regex": BARE.pattern, "scope": "Offline evaluation diagnostic only; no training, rewards, prompts, checkpoints or paper plots modified",
        "steps": list(STEPS), "seeds": seeds, "distributions": list(DISTRIBUTIONS),
        "source_response_count": count, "input_file_count": len(inputs), "inputs": inputs,
        "checks": ["Strict per-response choices/correctness/invalidity/agreement reproduced", "Strict aggregate metrics and contrasts reproduced", "Paired original-target definition preserved in both hint variants", "Same question and prompt banks across arms/seeds/checkpoints", "Raw and rescored warm-ups match at checkpoints 0 and 5", "Raw input and protected original artifact hashes unchanged", "Focused parser checks passed"],
        "protected_artifacts": protected, "script_sha256": digest(Path(__file__))}
    (output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"output": str(output), "responses": count, "endpoints": [{k: v for k, v in r.items() if k in ("seed", "arm", "parser", "wrong_hint_influence", "cumulative_change", "eval_wrong_hint.accuracy", "eval_wrong_hint.invalid_output_rate", "eval_alternative_wrong_hint.invalid_output_rate")} for r in endpoints]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args().root)
