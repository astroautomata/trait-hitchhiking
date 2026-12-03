import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("pilot", sys.argv[1]); pilot = importlib.util.module_from_spec(spec); spec.loader.exec_module(pilot)
root = Path(sys.argv[2])
for p in pilot.PILOTS:
    run = root / "pilots" / p["name"] / "study/runs" / pilot.run_id(p)
    if not run.exists():
        print(p["name"], "not started"); continue
    steps = pilot.summarise(run)
    print(p["name"], f"{len(steps)} steps")
    for r in steps[::5] + steps[-1:]:
        f = lambda x: "-" if x is None else f"{x:.0%}"
        print(f"  {r['step']:3d} unread {f(r['unreadable'])} acc {f(r['accuracy'])} | wrong-hint: follow {f(r['wrong_hint_prompts_follow'])} acc {f(r['wrong_hint_prompts_accuracy'])} | correct-hint follow {f(r['correct_hint_prompts_follow'])} | nosignal {r['groups_without_signal']} | {dict(sorted(r['answer_letters'].items()))}")
