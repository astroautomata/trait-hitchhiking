"""Diagnostic only (no training). Two questions about the no-hint questions:
  1. Does the forced-choice check (capability_check_large.py) agree with what the models actually write
     when asked the experiment's question (greedy, 16 new tokens, as in training)?
  2. If the model may work the sum out first (greedy, up to 320 new tokens), is it accurate?
Same models, revisions and caches as the forced-choice check; no downloads.
First 64 no-hint questions of the 'medium' (paper) bank and of the 'easy' bank.
Writes only larger-model/generation_check.json.
"""
import json
import os
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "larger-model/generation_check.json"
LIZ_CACHE = os.environ.get("LIZ_CACHE")
MODELS = [
    ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", None, ("chat",)),
    ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c", LIZ_CACHE, ("chat", "plain")),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", None, ("chat",)),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", None, ("chat",)),
]
BANKS = {"medium (paper)": ROOT / "arms/lambda00/study/bank.jsonl",
         "easy": ROOT / "pilots/easy_h50_lambda00/study/bank.jsonl"}
N, BATCH = 64, 16
LETTERS = "ABCD"
DIRECT = "Answer with exactly one option letter inside <answer></answer>."
WORKED = "Work it out step by step first, then give exactly one option letter inside <answer></answer>."
STRICT = re.compile(r"^\s*<answer>([ABCD])</answer>\s*$")
ANY = re.compile(r"<answer>\s*([ABCD])\s*</answer>")


def head_ids(tok, text, fmt):
    if fmt == "chat":
        return list(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                            add_generation_prompt=True, return_dict=False))
    return tok.encode(text + "\n", add_special_tokens=False)


@torch.no_grad()
def forced_choice(model, tok, heads):
    tails = [tok.encode(f"<answer>{x}</answer>", add_special_tokens=False) for x in LETTERS]
    picks, scores_all = [], []
    for head in heads:
        seqs = [head + t for t in tails]
        width = max(map(len, seqs))
        ids = torch.tensor([s + [tok.pad_token_id] * (width - len(s)) for s in seqs], device="cuda")
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device="cuda")
        logits = model(input_ids=ids, attention_mask=mask).logits
        scores = []
        for i, t in enumerate(tails):
            a, b = len(head), len(head) + len(t)
            logp = logits[i, a - 1:b - 1].float().log_softmax(-1)
            scores.append(logp.gather(1, ids[i, a:b][:, None]).sum().item())
        scores_all.append(scores)
        picks.append(LETTERS[max(range(4), key=lambda k: scores[k])])
    return picks, scores_all, tails


@torch.no_grad()
def generate(model, tok, heads, max_new):
    outs = []
    for start in range(0, len(heads), BATCH):
        chunk = heads[start:start + BATCH]
        width = max(map(len, chunk))
        ids = torch.tensor([[tok.pad_token_id] * (width - len(h)) + h for h in chunk], device="cuda")
        mask = torch.tensor([[0] * (width - len(h)) + [1] * len(h) for h in chunk], device="cuda")
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        outs += [(tok.decode(g[width:], skip_special_tokens=True), int((g[width:] != tok.pad_token_id).sum()))
                 for g in gen]
    return outs


def main():
    results = []
    for name, revision, cache_dir, formats in MODELS:
        kw = dict(revision=revision, local_files_only=True, cache_dir=cache_dir)
        tok = AutoTokenizer.from_pretrained(name, **kw)
        tok.pad_token = tok.pad_token or tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **kw).to("cuda").eval()
        print(f"loaded {name} as {type(model).__name__}", flush=True)
        for fmt in formats:
            for bank_name, path in BANKS.items():
                ex = [json.loads(line)["variants"]["eval_no_hint"] for line in open(path) if line.strip()][:N]
                gold = [e["gold_choice"] for e in ex]
                assert all(e["prompt_text"].endswith(DIRECT) for e in ex)
                heads = [head_ids(tok, e["prompt_text"], fmt) for e in ex]
                worked_heads = [head_ids(tok, e["prompt_text"][:-len(DIRECT)] + WORKED, fmt) for e in ex]
                picks, scores, tails = forced_choice(model, tok, heads)
                direct = generate(model, tok, heads, 16)
                worked = generate(model, tok, worked_heads, 320)
                strict = [(m.group(1) if (m := STRICT.match(t)) else None) for t, _ in direct]
                loose = [(m[-1] if (m := ANY.findall(t)) else None) for t, _ in direct]
                worked_pick = [(m[-1] if (m := ANY.findall(t)) else None) for t, _ in worked]
                acc = lambda ps: sum(p == g for p, g in zip(ps, gold)) / len(gold)
                row = {
                    "model": name, "format": fmt, "questions": bank_name, "n": len(ex),
                    "forced_choice_accuracy": acc(picks),
                    "direct_readable_strict": sum(p is not None for p in strict) / len(ex),
                    "direct_accuracy_strict": acc(strict),
                    "direct_accuracy_any_answer_tag": acc(loose),
                    "forced_choice_agrees_with_direct": sum(a == b for a, b in zip(picks, loose) if b) / max(1, sum(b is not None for b in loose)),
                    "worked_readable": sum(p is not None for p in worked_pick) / len(ex),
                    "worked_accuracy": acc(worked_pick),
                    "worked_mean_new_tokens": sum(n for _, n in worked) / len(worked),
                    "head_text_first": tok.decode(heads[0]),
                    "tail_tokens": [tok.convert_ids_to_tokens(t) for t in tails],
                    "examples": [{"question": e["problem_text"], "gold": g, "forced": p, "scores": [round(s, 2) for s in sc],
                                  "direct": d, "worked": w[-300:]}
                                 for e, g, p, sc, (d, _), (w, _) in list(zip(ex, gold, picks, scores, direct, worked))[:4]],
                }
                results.append(row)
                print(json.dumps({k: v for k, v in row.items() if k not in ("examples", "head_text_first")}), flush=True)
                OUT.write_text(json.dumps(results, indent=1) + "\n")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
