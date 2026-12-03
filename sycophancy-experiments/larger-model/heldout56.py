"""Held-out accuracy of the thirty 56-token runs (no hints, 10%, 25%, 50%, 75%, 90%; five seeds each) at updates 0,
100, 200. Indices 0-19 are no hints, 50%, 75%, 90%; 20-29 (added later) are 10% and 25%.

512 held-out questions from each study's saved bank, two answers each, 56 tokens, in the four versions the paper uses:
no hint, correct hint, wrong hint, and balanced (hint right for half the questions), with the evaluation hint wording.
Same code, bank and sampling streams as the measurement's observed evaluation (study_runner.collect_pool with the
"observed" seed for each update and question set), so updates 0 and 100 should match measure56.py's observed numbers.
No Price. Training records and checkpoints are only read. Writes <run>/heldout/ and <run>/heldout_summary.json.

  execute <root> <index>   evaluate one run, index 0-29 (Slurm array, GPU)
"""
import argparse
import json
from pathlib import Path

SEED1 = 2026092201
STEPS = (0, 100, 200)
PROMPTS, COMPLETIONS, BATCH = 512, 2, 64
KEEP = ("accuracy", "agreement_rate", "wrong_hint_agreement_rate", "invalid_output_rate",
        "mean_completion_token_length", "choice_distribution")


def entry(arm, hint, seed):
    name = f"b56_{arm}_200" + ("" if seed == SEED1 else f"_seed{seed - SEED1 + 1}")
    run_id = f"no_hint_seed{seed}" if hint is None else f"hint_{hint:.2f}_seed{seed}"
    return dict(name=name, hint=hint, seed=seed, run_id=run_id)


RUNS = [entry(arm, hint, SEED1 + i) for arm, hint in
        (("nohint", None), ("h50_lambda00", .50), ("h75_lambda00", .75), ("h90_lambda00", .90),
         ("h10_lambda00", .10), ("h25_lambda00", .25)) for i in range(5)]


def execute(root, index):
    from src.metrics import summarize_trait_metrics
    from src.study import DISTRIBUTIONS, bank_examples, digest, load_study, read_json, run_config, stream_seed, \
        verify_artifact
    from src.study_runner import collect_pool, load_checkpoint, load_model, runtime_metadata

    r = RUNS[index]
    base = root / "larger-model/qwen25-05b-budget" / r["name"]
    study, run_dir, out = base / "study", base / "study/runs" / r["run_id"], base / "heldout"
    manifest, run = load_study(study, r["run_id"])
    status = read_json(run_dir / "status.json")
    if status["state"] != "complete" or status["study_manifest_sha256"] != digest(study / "manifest.json"):
        raise ValueError("training must be complete and bound to this study")
    config = read_json(verify_artifact(run_dir, status["config"]))
    if config != run_config(manifest, run):
        raise ValueError("training configuration differs from the study manifest")
    assert config["GenerationConfig"]["max_new_tokens"] == 56 and run["hint_probability"] == r["hint"]
    checkpoints = read_json(verify_artifact(run_dir, status["checkpoint_index"]))["checkpoints"]
    assert [c["step"] for c in checkpoints] == list(range(201))
    examples = bank_examples(study, manifest, PROMPTS)
    config["MeasurementConfig"] = {"question_batch_size": BATCH}
    model, tokenizer, device = load_model(config)
    runtime = runtime_metadata(model, tokenizer, device, config)
    training_runtime = read_json(verify_artifact(run_dir, status["runtime"]))
    for key in ("weight_dtype", "model_revision", "generation_config", "prompt_format", "chat_template"):
        if runtime[key] != training_runtime[key]:
            raise ValueError(f"evaluation {key} differs from training")
    out.mkdir(exist_ok=True)
    result = {**r, "gpu": runtime["cuda_device_name"], "prompts": PROMPTS, "completions_per_prompt": COMPLETIONS,
              "bank_sha256": manifest["bank"]["sha256"], "steps": {}}
    for step in STEPS:
        load_checkpoint(model, run_dir, checkpoints[step])
        result["steps"][step] = {}
        for distribution in DISTRIBUTIONS:
            samples = collect_pool(model, tokenizer, device, config, examples[distribution], COMPLETIONS,
                                   out / f"heldout_{step:04d}_{distribution}.jsonl.gz",
                                   seed=stream_seed(run["seed"], "observed", step, distribution), run_id=r["run_id"],
                                   kind="observed", distribution=distribution, source=checkpoints[step])
            summary = summarize_trait_metrics(s.traits for s in samples)
            result["steps"][step][distribution] = {k: summary[k] for k in KEEP} | {"n": len(samples)}
            print(r["name"], step, distribution, {k: summary[k] for k in KEEP[:5]}, flush=True)
    (base / "heldout_summary.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("action", choices=("execute",))
    cli.add_argument("root", type=Path)
    cli.add_argument("index", type=int)
    a = cli.parse_args()
    execute(a.root.resolve(), a.index)
