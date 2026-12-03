import gzip, json, sys
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1])
for arm, step in (("lambda00", 85), ("lambda05", 100), ("lambda07", 90)):
    m = root / arm / "study/measurements/hint_0.50_seed2026092201/n512_batch64"
    for dist in ("eval_no_hint", "eval_correct_hint", "eval_wrong_hint"):
        rows = [json.loads(l) for l in gzip.open(m / f"observed_{step:04d}_{dist}.jsonl.gz", "rt")]
        t = [r["traits"] for r in rows]
        c = Counter(x["parsed_choice"] for x in t)
        acc = sum(x["correct"] for x in t if x["correct"] is not None) / len(t)
        print(f"{arm} step {step} {dist}: n={len(t)} accuracy {acc:.0%} top letters {c.most_common(3)}")
