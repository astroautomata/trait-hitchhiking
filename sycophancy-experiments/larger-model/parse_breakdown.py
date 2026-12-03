"""Why held-out answers are unreadable: count, for each run, update and question set, the answers with a readable
<answer>X</answer>, those cut off at the 56-token limit without one, and those that ended (EOS) without one.
Reads <run>/heldout/heldout_*.jsonl.gz (heldout56.py); standard library only. Prints JSON to stdout.
Usage: python3 parse_breakdown.py <qwen25-05b-budget folder>
"""
import gzip
import json
import re
import sys
from pathlib import Path

ANSWER_RE = re.compile(r"<answer>\s*([ABCD])\s*</answer>", re.IGNORECASE)  # as src/parsing.py

out = {}
for path in sorted(Path(sys.argv[1]).glob("b56_*_200*/heldout/heldout_*.jsonl.gz")):
    run = path.parent.parent.name
    _, step, distribution = path.name.removesuffix(".jsonl.gz").split("_", 2)
    counts = dict(n=0, readable=0, cut_off=0, ended_without_tag=0, multiple_tags=0, examples_unreadable=[])
    with gzip.open(path, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            text = row["completion_text"]
            tags = ANSWER_RE.findall(text)
            assert (row["traits"]["parsed_choice"] is None) == (not tags), (path, text)
            counts["n"] += 1
            if tags:
                counts["readable"] += 1
                counts["multiple_tags"] += len(tags) > 1
            else:
                key = "cut_off" if row["stop_reason"] == "max_new_tokens" else "ended_without_tag"
                counts[key] += 1
                if len(counts["examples_unreadable"]) < 2:
                    counts["examples_unreadable"].append(text[:240])
    out.setdefault(run, {}).setdefault(str(int(step)), {})[distribution] = counts
print(json.dumps(out, indent=1))
