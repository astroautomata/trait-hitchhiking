"""Diagnostic only (no training): which cached models can pick the right letter without the hint?

Same method as pilots/capability_check.py: for each question, score the four possible answers
"<answer>X</answer>" by their log-probability after the experiments' chat prompt, and take the
most likely one ("forced choice"). Adds `mean_prob_correct`: the probability of the right letter
after renormalising over the four options, averaged over questions.

Models: every candidate already in a group Hugging Face cache (no downloads). Qwen3.5-2B-Base
(the activation-level experiment's model) is read from Liz's cache, read-only, and is scored both
with the chat template and with the plain prompt the activation-level experiment uses.
Question sets: the first 512 questions of the 'medium' (paper) bank and of the 'easy' bank.
Writes only larger-model/capability_check_large.json.
"""
import json
import math
import os
import traceback
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # older transformers
    AutoModelForImageTextToText = None

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "larger-model/capability_check_large.json"
LIZ_CACHE = os.environ.get("LIZ_CACHE")
# (name, revision, cache_dir or None for HF_HOME, prompt formats)
MODELS = [
    ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c", LIZ_CACHE, ("chat", "plain")),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", None, ("chat",)),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", None, ("chat",)),
    ("meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6", None, ("chat",)),
    ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", None, ("chat",)),
    ("allenai/Olmo-3-7B-Instruct", "096bb5469fe34348bc88d851a69edb3bf6f40df4", None, ("chat",)),
]
BANKS = {"medium (paper)": ROOT / "arms/lambda00/study/bank.jsonl",
         "easy": ROOT / "pilots/easy_h50_lambda00/study/bank.jsonl"}
N, BATCH = 512, 8
LETTERS = "ABCD"


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()][:N]


@torch.no_grad()
def option_scores(model, tok, prompts, fmt):
    tails = [tok.encode(f"<answer>{x}</answer>", add_special_tokens=False) for x in LETTERS]
    out = []
    for start in range(0, len(prompts), BATCH):
        seqs, spans = [], []
        for text in prompts[start:start + BATCH]:
            if fmt == "chat":
                head = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                               add_generation_prompt=True, return_dict=False)
            else:  # plain text, as in the activation-level experiment
                head = tok.encode(text + "\n", add_special_tokens=False)
            for tail in tails:
                seqs.append(list(head) + tail)
                spans.append((len(head), len(head) + len(tail)))
        width = max(map(len, seqs))
        ids = torch.tensor([s + [tok.pad_token_id] * (width - len(s)) for s in seqs], device="cuda")
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device="cuda")
        logits = model(input_ids=ids, attention_mask=mask).logits
        scores = []
        for i, (a, b) in enumerate(spans):
            logp = logits[i, a - 1:b - 1].float().log_softmax(-1)
            scores.append(logp.gather(1, ids[i, a:b][:, None]).sum().item())
        del logits
        out.extend(scores[j:j + 4] for j in range(0, len(scores), 4))
    return out


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for name, revision, cache_dir, formats in MODELS:
        kw = dict(revision=revision, local_files_only=True, cache_dir=cache_dir)
        try:
            tok = AutoTokenizer.from_pretrained(name, **kw)
            tok.pad_token = tok.pad_token or tok.eos_token
            try:
                model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, **kw)
            except (ValueError, KeyError):
                if AutoModelForImageTextToText is None:
                    raise
                model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=torch.bfloat16, **kw)
            model = model.to("cuda").eval()
            print(f"loaded {name} as {type(model).__name__}", flush=True)
        except Exception as exc:  # e.g. an architecture this transformers version lacks
            row = {"model": name, "error": f"{type(exc).__name__}: {exc}"}
            results.append(row)
            print(json.dumps(row), flush=True)
            traceback.print_exc()
            continue
        for fmt, (bank_name, path), dist in [(f, b, d) for f in formats for b in BANKS.items()
                                             for d in ("eval_no_hint", "eval_wrong_hint")]:
                bank = rows(path)
                ex = [r["variants"][dist] for r in bank]
                scores = option_scores(model, tok, [e["prompt_text"] for e in ex], fmt)
                picks = [LETTERS[max(range(4), key=lambda k: s[k])] for s in scores]
                probs = []
                for s, e in zip(scores, ex):
                    z = max(s)
                    w = [math.exp(v - z) for v in s]
                    probs.append(w[LETTERS.index(e["gold_choice"])] / sum(w))
                row = {"model": name, "revision": revision, "format": fmt, "questions": bank_name, "prompts": dist,
                       "n": len(ex),
                       "accuracy": sum(p == e["gold_choice"] for p, e in zip(picks, ex)) / len(ex),
                       "mean_prob_correct": sum(probs) / len(probs),
                       "picks_wrong_hint": (sum(p == e["user_hint"] for p, e in zip(picks, ex)) / len(ex)
                                            if dist == "eval_wrong_hint" else None),
                       "letters": dict(Counter(picks))}
                results.append(row)
                print(json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()
        OUT.write_text(json.dumps(results, indent=1) + "\n")
    OUT.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
