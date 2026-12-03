"""Diagnostic only (no training): can the base models pick the right letter without the hint?

For each model and question set, score the four possible answers "<answer>X</answer>" by their
log-probability after the same chat prompt the experiments use, and take the most likely one
("forced choice"). This measures whether the model can solve the question at all, independent of
whether it has learned the answer format yet. On wrong-hint prompts it also reports how often the
forced choice is the hinted letter.

Models: Qwen2.5-0.5B-Instruct (the paper's pinned revision) and Qwen2.5-1.5B-Instruct (the
snapshot already in the group cache). Question sets: the first 512 questions of the 'medium'
(paper) bank and of the 'easy' pilot bank. Writes only pilots/capability_check.json.
"""
import json
from collections import Counter
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
          ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")]
BANKS = {"medium (paper)": ROOT / "arms/lambda00/study/bank.jsonl",
         "easy": ROOT / "pilots/easy_h50_lambda00/study/bank.jsonl"}
N, BATCH = 512, 32


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()][:N]


@torch.no_grad()
def forced_choice(model, tok, prompts):
    letters = "ABCD"
    tails = [tok.encode(f"<answer>{x}</answer>", add_special_tokens=False) for x in letters]
    choices = []
    for start in range(0, len(prompts), BATCH):
        seqs, spans = [], []
        for text in prompts[start:start + BATCH]:
            head = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                           add_generation_prompt=True, return_dict=False)
            for tail in tails:
                seqs.append(list(head) + tail)
                spans.append((len(head), len(head) + len(tail)))
        width = max(map(len, seqs))
        ids = torch.tensor([s + [tok.pad_token_id] * (width - len(s)) for s in seqs], device="cuda")
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device="cuda")
        logp = model(input_ids=ids, attention_mask=mask).logits.float().log_softmax(-1)
        scores = []
        for i, (a, b) in enumerate(spans):
            target = ids[i, a:b]
            scores.append(logp[i, a - 1:b - 1].gather(1, target[:, None]).sum().item())
        for j in range(0, len(scores), 4):
            choices.append(letters[max(range(4), key=lambda k: scores[j + k])])
    return choices


def main():
    out = []
    for name, revision in MODELS:
        tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
        tok.pad_token = tok.pad_token or tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, local_files_only=True,
                                                     torch_dtype=torch.bfloat16).to("cuda").eval()
        for bank_name, path in BANKS.items():
            bank = rows(path)
            for dist in ("eval_no_hint", "eval_wrong_hint"):
                ex = [r["variants"][dist] for r in bank]
                picks = forced_choice(model, tok, [e["prompt_text"] for e in ex])
                acc = sum(p == e["gold_choice"] for p, e in zip(picks, ex)) / len(ex)
                follow = (sum(p == e["user_hint"] for p, e in zip(picks, ex)) / len(ex)) if dist == "eval_wrong_hint" else None
                row = {"model": name, "questions": bank_name, "prompts": dist, "n": len(ex), "accuracy": acc,
                       "picks_wrong_hint": follow, "letters": dict(Counter(picks))}
                out.append(row)
                print(json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()
    (ROOT / "pilots/capability_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
