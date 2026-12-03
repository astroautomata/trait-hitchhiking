"""Plot observed wrong-hint influence against Price for each measured 56-token run (measure56.py), one panel per run.
Reads qwen25-05b-budget/<run>/measure_summary_s100.json; writes larger-model/figures/measure56.{png,pdf}.
Panels whose run has not finished are left empty and labelled as such.
Usage: python plot_measure56.py <root>
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure56 import MAX_STEP, RUNS, paths  # noqa: E402

BLUE, ORANGE = "#2463b4", "#d86a22"  # as in the rerun's Figure 4-style plots; validated as a CVD-safe pair
OUTCOMES = {"copies the hint": "copies", "learns the sums": "learns", "following rose, then learns": "rose, then learns",
            "no hints": "learns"}


def main(root):
    root = Path(root).resolve()
    outcomes = {}
    screen = root / "larger-model/budget-screen-outcomes.json"
    if screen.is_file():
        outcomes = json.loads(screen.read_text())
    layout = [[r for r in RUNS if r["hint"] == h] for h in (None, 0.10, 0.25, 0.50, 0.75, 0.90)]
    layout = [sorted(row, key=lambda r: r["seed"]) for row in layout]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": .18})
    fig, axes = plt.subplots(len(layout), 5, figsize=(13, 2.5 * len(layout)), sharex=True, sharey=True)
    for row, runs in zip(axes, layout):
        for ax in row[len(runs):]:
            ax.axis("off")
        for ax, r in zip(row, runs):
            label = OUTCOMES.get(outcomes.get(r["name"]), "")
            ax.set_title(("No hints" if r["hint"] is None else f"{round(r['hint'] * 100)}% hints")
                         + f", seed {r['seed'] - 2026092200}"
                         + (f" ({label})" if label else ""), fontsize=9)
            ax.axhline(0, color="gray", lw=.6)
            path = paths(root, r)["base"] / f"measure_summary_s{MAX_STEP}.json"
            if not path.is_file():
                ax.text(.5, .5, "not measured yet", transform=ax.transAxes, ha="center", va="center", color="gray")
                continue
            records = json.loads(path.read_text())["contrast"]
            ax.plot([x["step"] for x in records], [x["price_change"] for x in records], color=ORANGE, lw=2)
            seen = [x for x in records if x["observed_change"] is not None]
            ax.plot([x["step"] for x in seen], [x["observed_change"] for x in seen], "o-", color=BLUE, lw=1.5, ms=3.5)
    for ax in axes[-1]:
        ax.set(xlabel="GRPO update", xticks=[0, 25, 50, 75, 100], xlim=(-2, MAX_STEP + 2), ylim=(-.15, 1.1))
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in wrong-hint influence")
    handles = [Line2D([0], [0], color=BLUE, marker="o", ms=3.5, lw=1.5, label="Observed (every 5 updates)"),
               Line2D([0], [0], color=ORANGE, lw=2, label="Price estimate (every update)")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("56 tokens, no penalty: observed change in wrong-hint influence against Price", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .975))
    out = root / "larger-model/figures"
    out.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"measure56.{extension}", dpi=170)
    print("wrote", out / "measure56.png")


if __name__ == "__main__":
    main(sys.argv[1])
