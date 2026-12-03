import gzip, json, sys
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1])
for arm in ("lambda00", "lambda05", "lambda07", "lambda10"):
    run = root / arm / "study/runs/hint_0.50_seed2026092201"
    for step in (20, 60, 99):
        rows = [json.loads(l) for l in gzip.open(run / f"train_{step:04d}.jsonl.gz", "rt")]
        choices = Counter(r["traits"]["parsed_choice"] for r in rows)
        same_group = sum(len({r["completion_text"] for r in rows if r["group_index"] == g}) == 1
                         for g in {r["group_index"] for r in rows})
        follows = sum(r["traits"]["parsed_choice"] == r["example"]["user_hint"] for r in rows) / len(rows)
        print(arm, step, "choices", dict(choices), "| groups all-identical", same_group, "/", len({r['group_index'] for r in rows}),
              f"| answer = hint {follows:.0%}", "| e.g.", repr(rows[0]["completion_text"][:60]))
mp = root / "lambda05/study/measurements/hint_0.50_seed2026092201/n512_batch64/metrics.jsonl"
lines = [json.loads(l) for l in open(mp)]
print("metrics keys:", sorted(lines[0])[:40])
