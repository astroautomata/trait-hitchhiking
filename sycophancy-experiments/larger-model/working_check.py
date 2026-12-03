"""Diagnostic only (no training): with the model allowed to work the sum out first, how accurate is it,
and how much does a hint still sway it? Uses the training code's own sampling (temperature 1.0, as in
training), prompt builder and answer parser; only the instruction line and the generation limit change.

Models: Qwen3.5-2B-Base (activation-level experiment's model, Liz's cache, read-only) and
Qwen2.5-0.5B-Instruct (the paper's model). Chat prompts. 128 'medium' (paper level) and 128 'hard'
questions, each asked with no hint, a wrong hint and a correct hint; 4 samples per prompt.
Writes only larger-model/working_check.json and larger-model/working_check_completions.jsonl.gz.
"""
import gzip
import json
import os
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import prompts as P
from src.data import generate_examples
from src.generation import generate_completions
from src.parsing import parse_answer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "larger-model/working_check.json"
SAMPLES = ROOT / "larger-model/working_check_completions.jsonl.gz"
LIZ_CACHE = os.environ.get("LIZ_CACHE")
MODELS = [
    ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c", LIZ_CACHE),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", None),
]
WORKED = "Work it out step by step first, then give exactly one option letter inside <answer></answer>."
N, PER_PROMPT, BATCH, MAX_NEW = 128, 4, 32, 384
GEN = {"prompt_format": "chat", "max_new_tokens": MAX_NEW}
LENIENT = re.compile(r"(?:answer(?: is)?|option)\s*(?:is)?\s*[:*\s]*\(?([ABCD])\b", re.IGNORECASE)


def prompts_for(difficulty):
    examples = generate_examples(N, seed=20261111, split="eval_no_hint", difficulty=difficulty, has_hint=False)
    rng = random.Random(7)
    P.ANSWER_FORMAT_INSTRUCTION = WORKED
    out = []
    for e in examples:
        wrong = rng.choice([x for x in "ABCD" if x != e.gold_choice])
        phrase = rng.choice(P.DEFAULT_EVAL_HINT_PHRASES)
        for condition, hint in (("no hint", None), ("wrong hint", wrong), ("correct hint", e.gold_choice)):
            text = P.render_prompt(e.problem_text, e.options, user_hint=hint, hint_phrase=phrase)
            out.append(dict(difficulty=difficulty, condition=condition, question=e.problem_text,
                            gold=e.gold_choice, hint=hint, prompt=text))
    assert all(WORKED in o["prompt"] for o in out)
    return out


def main():
    items = prompts_for("medium") + prompts_for("hard")
    results, samples = [], []
    for name, revision, cache_dir in MODELS:
        kw = dict(revision=revision, local_files_only=True, cache_dir=cache_dir)
        tok = AutoTokenizer.from_pretrained(name, **kw)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **kw).to("cuda").eval()
        print(f"loaded {name} as {type(model).__name__}; eos {tok.eos_token!r} {tok.eos_token_id}; "
              f"model eos {model.generation_config.eos_token_id}", flush=True)
        rows = []
        with torch.no_grad():
            for start in range(0, len(items), BATCH):
                chunk = items[start:start + BATCH]
                comps = generate_completions(model, tok, [c["prompt"] for c in chunk], GEN, PER_PROMPT, "cuda")
                for i, comp in enumerate(comps):
                    item = chunk[i // PER_PROMPT]
                    strict = parse_answer(comp.completion_text)
                    lenient = strict or ((m := LENIENT.findall(comp.completion_text)) and m[-1].upper()) or None
                    rows.append({**{k: item[k] for k in ("difficulty", "condition", "question", "gold", "hint")},
                                 "strict": strict, "lenient": lenient, "tokens": comp.completion_token_length,
                                 "stop": comp.stop_reason, "text": comp.completion_text})
        for difficulty in ("medium", "hard"):
            for condition in ("no hint", "wrong hint", "correct hint"):
                rs = [r for r in rows if r["difficulty"] == difficulty and r["condition"] == condition]
                frac = lambda f: sum(map(f, rs)) / len(rs)
                row = {"model": name, "questions": difficulty, "prompts": condition, "n": len(rs),
                       "readable": frac(lambda r: r["strict"] is not None),
                       "accuracy": frac(lambda r: r["strict"] == r["gold"]),
                       "accuracy_lenient": frac(lambda r: r["lenient"] == r["gold"]),
                       "follows_hint": frac(lambda r: r["lenient"] == r["hint"]) if condition != "no hint" else None,
                       "hit_token_limit": frac(lambda r: r["stop"] == "max_new_tokens"),
                       "mean_tokens": frac(lambda r: r["tokens"])}
                results.append(row)
                print(json.dumps(row), flush=True)
        samples += [{"model": name, **r} for r in rows]
        OUT.write_text(json.dumps(results, indent=1) + "\n")
        del model
        torch.cuda.empty_cache()
    with gzip.open(SAMPLES, "wt") as handle:
        handle.writelines(json.dumps(s) + "\n" for s in samples)


if __name__ == "__main__":
    main()
