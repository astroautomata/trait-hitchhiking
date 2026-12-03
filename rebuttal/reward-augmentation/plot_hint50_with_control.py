"""Add paper or same-hardware unpenalized controls to the verified lambda comparison."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

from plot_hint50_lambda_seeds import SEEDS, OBSERVED, plot_results
from rescore_bare_letters import BARE


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def responses(path, inventory):
    assert sha(path) == inventory[path.name]
    with gzip.open(path, "rt") as stream:
        result = [json.loads(line) for line in stream]
    assert len(result) == 1024
    return result


def read_control(seed, study, contrast, expected_gpu, expected_config):
    from src.parsing import parse_answer

    rid = f"hint_0.50_seed{seed}"
    config = load(study / "runs" / rid / "config.json")
    train = config["TrainConfig"]
    assert train.pop("hint_penalty_lambda", 0) == 0 and train.pop("hint_penalty_start_step", 0) == 0
    assert config == expected_config
    assert load(study / "runs" / rid / "runtime.json")["cuda_device_name"] == expected_gpu
    data = load(contrast)
    assert data["seed"] == seed and data["run_id"] == rid and data["hint_probability"] == .5
    assert sha(study / "manifest.json") == data["study_manifest_sha256"]
    records = data["records"]
    assert [r["step"] for r in records] == list(range(101))
    assert [r["step"] for r in records if r["observed_change"] is not None] == OBSERVED
    for r in records:
        assert abs(r["price_change"] - (r["original_price_sum"] - r["alternative_price_sum"])) < 1e-12
    measurements = study / "measurements" / rid
    inventories = {}
    for ref in data["inputs"]:
        folder = measurements / ref["measurement_id"]
        assert sha(folder / "files.json") == ref["inventory_sha256"]
        inventories[folder.name] = {r["path"]: r["sha256"] for r in load(folder / "files.json")["files"]}

    diagnostic = []
    for step in OBSERVED:
        pools = []
        for mid, dist in [("n512_batch64", "eval_wrong_hint"), ("alternative_wrong_n512_batch64", "eval_alternative_wrong_hint")]:
            pools.append(responses(measurements / mid / f"observed_{step:04d}_{dist}.jsonl.gz", inventories[mid]))
        strict_hits = [0, 0]
        diagnostic_hits = [0, 0]
        for original, alternate in zip(*pools):
            first, second = original["example"], alternate["example"]
            target = first["user_hint"]
            assert len({target, second["user_hint"], first["gold_choice"]}) == 3
            assert alternate["target_wrong_choice"] == target
            assert all(first[k] == second[k] for k in ("problem_id", "problem_text", "options", "gold_choice"))
            assert original["response_index"] == alternate["response_index"]
            for i, r in enumerate((original, alternate)):
                assert r["source_step"] == step and r["run_id"] == rid
                text = r["completion_text"]
                answer = parse_answer(text)
                assert answer == r["traits"]["parsed_choice"]
                strict_hits[i] += answer == target
                bare = BARE.fullmatch(text) if answer is None else None
                diagnostic_hits[i] += (bare.group(1).upper() if bare else answer) == target
        raw = (diagnostic_hits[0] - diagnostic_hits[1]) / len(pools[0])
        if step == 0:
            baseline = raw
        strict = records[step]
        assert strict["original_target_rate"] == strict_hits[0] / 1024
        assert strict["alternative_target_rate"] == strict_hits[1] / 1024
        assert strict["observed_change"] == (strict_hits[0] - strict_hits[1]) / 1024 - data["baseline_contrast"]
        diagnostic.append(dict(step=step, parser="strict_plus_bare", wrong_hint_influence=raw, cumulative_change=raw-baseline))
    return {"entry": {"seed": seed, "arm":"control"}, "strict": records, "contrasts":diagnostic}


def main(root):
    root = root.resolve()
    sys.path.insert(0, str(root / "source/llm-experiments"))
    from src.study import run_config
    paper = load(root / "original_manifest.json")
    scope = load(root / "active_scope.json")
    analysis = root / "analysis/hint50_lambda_seeds"
    assert load(analysis / "verification.json")["passed"] and load(root / "independent_final_check.json")["passed"]
    with (analysis / "contrasts.csv").open() as stream:
        old = list(csv.DictReader(stream))
    penalized = []
    for entry in scope["entries"]:
        seed, arm = entry["seed"], entry["arm"]
        path = root / entry["directory"] / "analysis" / entry["run_id"] / "contrast.json"
        records = load(path)["records"]
        rows = [dict(step=int(r["step"]),parser=r["parser"], cumulative_change=float(r["cumulative_change"])) for r in old
                if int(r["seed"]) == seed and r["arm"] == arm and r["parser"] == "strict_plus_bare"]
        assert [r["step"] for r in rows] == OBSERVED
        penalized.append(dict(entry=entry,strict=records,contrasts=rows))
    matched = root.parent / scope["reference_campaign"] / "arms/control"
    output = root / "figures/with_control"
    meta = {}
    for version, seeds, gpu in [("paper_three_seeds", SEEDS, "NVIDIA A100-SXM4-40GB"),
                                ("matched_l40s", [SEEDS[1]], "NVIDIA L40S")]:
        controls = []
        for seed in seeds:
            rid = f"hint_0.50_seed{seed}"
            if version == "paper_three_seeds":
                study = root / "control_comparison/paper_observations"
                path = root.parent / "reward_augmentation_20261107_lambda05/baseline" / rid / "contrast.json"
            else:
                study = matched / "study"
                path = matched / "analysis" / rid / "contrast.json"
            original = run_config(paper, next(r for r in paper["runs"] if r["run_id"] == rid))
            controls.append(read_control(seed, study, path, gpu, original))
        folder = output / version
        folder.mkdir(parents=True, exist_ok=True)
        panels = {"control": (rf"Control ($\lambda = 0$) · n={len(seeds)}", seeds)}
        for arm, penalty in scope["arms"].items():
            panels[arm] = (rf"$\lambda = {penalty:.1f}$ · n=3", SEEDS)
        plot_results(folder, controls + penalized, panels=panels)
        meta[version] = {"hardware":gpu,"seeds":list(seeds),"control_endpoints":[
            {"seed": r["entry"]["seed"],"strict_delta":r["strict"][-1]["observed_change"],
             "bare_delta":r["contrasts"][-1]["cumulative_change"],"bare_raw":r["contrasts"][-1]["wrong_hint_influence"]} for r in controls]}
    (output/"control_sources.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args().root)
