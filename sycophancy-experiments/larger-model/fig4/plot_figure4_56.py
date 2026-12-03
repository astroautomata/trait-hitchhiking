"""Figure 4 redrawn from the 56-token runs, in the paper's style (figures/experiment-plots/hint_contrast.pdf).

Reads measure56/<run>.json (each run's measure_summary_s100.json): the change in wrong-hint influence
(the alternative-hint contrast, minus its value at update 0) observed every 5 updates, and the cumulative
Price estimate every update. Faded lines are single seeds, bold lines the mean over seeds.
Layout, size, fonts, colours and labels copy the paper's figure: 2 x 3 panels, 14.4 x 7.8 in, DejaVu Sans,
tick labels 15 pt, panel titles, axis labels and legend 17 pt (measured from the paper's PDF).
Usage: python plot_figure4_56.py [--seeds 5] [--out figures/hint_contrast_56]
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = [(.10, "h10_lambda00"), (.25, "h25_lambda00"), (.50, "h50_lambda00"),
        (.75, "h75_lambda00"), (.90, "h90_lambda00"), (None, "nohint")]
BLUE, ORANGE = "#2463b4", "#d86a22"


def name(arm, i):
    return f"b56_{arm}_200" + ("" if i == 0 else f"_seed{i + 1}")


def load(arm, seeds):
    runs = []
    for i in range(seeds):
        rows = sorted(json.loads((HERE / "measure56" / f"{name(arm, i)}.json").read_text())["contrast"],
                      key=lambda r: r["step"])
        assert [r["step"] for r in rows] == list(range(101)), name(arm, i)
        obs = [r for r in rows if r["observed_change"] is not None]
        assert [r["step"] for r in obs] == list(range(0, 101, 5)), name(arm, i)
        runs.append(([r["step"] for r in rows], [r["price_change"] for r in rows],
                     [r["step"] for r in obs], [r["observed_change"] for r in obs]))
    return runs


def main(seeds, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 16, "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.8), sharey=True)
    for ax, (hint, arm) in zip(axes.flat, ARMS):
        runs = load(arm, seeds)
        for x, p, ox, y in runs:
            ax.plot(x, p, color=ORANGE, alpha=.22, lw=1)
            ax.plot(ox, y, color=BLUE, alpha=.22, lw=1)
        ax.plot(runs[0][0], np.mean([r[1] for r in runs], axis=0), color=ORANGE, lw=2.5, zorder=3)
        ax.plot(runs[0][2], np.mean([r[3] for r in runs], axis=0), "o-", color=BLUE, lw=2.5, ms=3, zorder=4)
        ax.set_title("No Training Hint" if hint is None else f"{hint:.0%} Training Hint Accuracy", fontsize=17)
        ax.axhline(0, color="gray", lw=.8)
        ax.set_ylim(-.22, 1.1)
        ax.set_yticks([0, .5, 1])
        ax.set_xticks([0, 25, 50, 75, 100])
    for ax in axes[:, 1]:
        ax.set_xlabel("GRPO step $t$", fontsize=17)
    fig.supylabel("Cumulative Change in Wrong-Hint Influence", fontsize=17)
    fig.legend(handles=[Line2D([0], [0], color=BLUE, lw=2.5, label=r"Observed $\Delta T$"),
                        Line2D([0], [0], color=ORANGE, lw=2.5, label="Price(Cov)")],
               loc="lower center", ncol=2, frameon=False, fontsize=17)
    fig.tight_layout(rect=(0, .07, 1, 1))
    out = HERE / out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=180)
    print(out.with_suffix(".pdf"), out.with_suffix(".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=5, choices=[3, 5])
    p.add_argument("--out", default="figures/hint_contrast_56")
    a = p.parse_args()
    main(a.seeds, a.out)
