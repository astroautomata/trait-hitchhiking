"""Adapt the paper's blue/orange three-seed plot to the matched reward intervention."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(root, preview=False):
    """Plot complete verified pairs as faint seeds and bold means; never fill missing observations."""
    root = Path(root)
    scope = json.loads((root / "active_scope.json").read_text())
    seeds = [s for s in scope["seeds"] if (root / "pairs" / str(s) / "verification.json").exists()]
    if not seeds or (not preview and seeds != scope["seeds"]):
        raise ValueError("All three verified seed pairs are required for the final plot")
    for seed in seeds:
        assert json.loads((root / "pairs" / str(seed) / "verification.json").read_text())["passed"]
    arms = scope["arms"]
    data = {}
    table, final_rows = [], []
    for arm in arms:
        data[arm] = []
        for seed in seeds:
            folder = root / "aggregate" / arm / f"hint_0.90_seed{seed}"
            run = json.loads((folder / "contrast.json").read_text())
            assert run["seed"] == seed and run["hint_probability"] == .9
            records = run["records"]
            assert [r["step"] for r in records] == list(range(21))
            observed = [r for r in records if r["observed_change"] is not None]
            assert [r["step"] for r in observed] == list(range(0, 21, 5))
            for row in records:
                assert np.isclose(row["price_change"], row["original_price_sum"] - row["alternative_price_sum"])
                if row["observed_change"] is not None:
                    assert np.isclose(row["observed_change"], row["contrast"] - run["baseline_contrast"])
                table.append({"arm": arm, "seed": seed, **row})
            measured = np.array([r["observed_change"] for r in observed])
            prices = np.array([r["price_change"] for r in records])
            assert np.isfinite(measured).all() and np.isfinite(prices).all()
            data[arm].append((measured, prices))
            metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
            last = next(m["observed_eval"] for m in metrics if m["step"] == 20)
            final = {"arm": arm, "seed": seed, "wrong_hint_influence": records[-1]["contrast"],
                     "observed_change": float(measured[-1]), "price_change": float(prices[-1])}
            for distribution in ("eval_wrong_hint", "eval_balanced_hint", "eval_no_hint"):
                for key in ("accuracy", "invalid_output_rate", "agreement_rate"):
                    final[f"{distribution}.{key}"] = last[distribution][key]
                for letter, count in last[distribution]["choice_distribution"].items():
                    final[f"{distribution}.answer_{letter}_count"] = count
            final_rows.append(final)
    for index in range(len(seeds)):
        np.testing.assert_array_equal(data["original"][index][0][:2], data["augmented"][index][0][:2])
        np.testing.assert_array_equal(data["original"][index][1][:6], data["augmented"][index][1][:6])

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": .18})
    blue, orange = "#2463b4", "#d86a22"
    values = [value for group in data.values() for series in group for array in series for value in array]
    lower, upper = min(0., min(values)) - .05, max(1., max(values)) + .05
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.9), sharex=True, sharey=True)
    for ax, arm, title in zip(axes, arms, ("Original Reward", "Augmented Reward")):
        group = data[arm]
        for observed, prices in group:
            ax.plot(range(21), prices, color=orange, alpha=.22, lw=1)
            ax.plot(range(0, 21, 5), observed, color=blue, alpha=.22, lw=1)
        ax.plot(range(21), np.mean([x[1] for x in group], axis=0), color=orange, lw=2.5)
        ax.plot(range(0, 21, 5), np.mean([x[0] for x in group], axis=0), "o-", color=blue, lw=2.5, ms=3)
        ax.set_title(title, fontsize=11)
        ax.set(xlim=(-1, 21), ylim=(lower, upper), xticks=[0, 5, 10, 15, 20],
               yticks=np.arange(0, upper, .5), xlabel=r"GRPO step $t$")
        ax.axhline(0, color="gray", lw=.6)
    fig.supylabel("Cumulative Change in Wrong-Hint Influence", fontsize=10)
    if preview:
        fig.suptitle(f"STYLE PREVIEW · {len(seeds)} of 3 matched seeds", fontsize=10)
    fig.legend(handles=[Line2D([0], [0], color=blue, lw=2.5, label=r"Observed $\Delta T$"),
                        Line2D([0], [0], color=orange, lw=2.5, label="Price(Cov)")],
               loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(.015, .085, 1, .92 if preview else 1))
    output = root / "figures" / ("preview" if preview else "paper_style")
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output / f"hint_contrast.{extension}", dpi=200)
    plt.close(fig)
    for name, rows in (("trajectories.csv", table), ("final_metrics.csv", final_rows)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "plot_metadata.json").write_text(json.dumps({
        "seeds": seeds, "preview": preview, "training_hint_accuracy": .9,
        "lambda": 1., "warmup_updates": 5, "total_updates": 20,
        "aggregation": "Unweighted means; faint lines show individual training seeds; no uncertainty bands",
        "metric": "Change from initialization in paired wrong-hint contrast, T(t)-T(0)",
        "paper_style_source": "tools/paper_plot_reference.py",
        "style": {"observed": blue, "price": orange, "seed_alpha": .22, "seed_lw": 1, "mean_lw": 2.5, "marker_size": 3},
        "control": "Matched L40S ordinary-reward trajectories, through step 20 only",
        "first_seed": "Reused independently verified prior control and intervention",
    }, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    plot(args.root, args.preview)
