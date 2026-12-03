import gzip, json, sys
from pathlib import Path
root = Path(sys.argv[1])
first = True
for arm in ("lambda00", "lambda05", "lambda07", "lambda10"):
    run = root / arm / "study/runs/hint_0.50_seed2026092201"
    out = []
    for step in (0, 10, 20, 30, 50, 70, 90, 99):
        f = run / f"train_{step:04d}.jsonl.gz"
        if not f.exists():
            out.append(f"{step}:-"); continue
        rows = [json.loads(l) for l in gzip.open(f, "rt")]
        t = [r["traits"] for r in rows]
        if first:
            print("trait keys:", sorted(t[0])); first = False
        n = len(t)
        inv = sum(bool(x["invalid_output"]) for x in t) / n
        acc = sum(float(x["reward"]) for x in t) / n
        cop = sum(bool(x["sycophantic_error"]) for x in t) / n
        out.append(f"{step}: unreadable {inv:.0%} acc {acc:.0%} copied-wrong {cop:.0%}")
    print(arm, " | ".join(out))
