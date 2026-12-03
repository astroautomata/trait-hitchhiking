"""Plot matched pilot trajectories using the paper's cumulative influence measure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from plot_comparison import trajectory


def plot(root):
    """Read a verified pilot campaign and export its two-panel figure and plotted data."""
    root = Path(root).resolve()
    scope = json.loads((root / "active_scope.json").read_text())
    verification = json.loads((root / "independent_verification.json").read_text())
    assert json.loads((root / "warmup_verification.json").read_text())["passed"]
    assert verification["held_out_steps_0_and_5_match_reference"]
    assert len(scope["run_ids"]) == 1
    run_id = scope["run_ids"][0]
    start, end = scope["warmup_updates"], scope["total_updates"]
    data = [trajectory(root, run_id, baseline) for baseline in (True, False)]
    paths = [root / "baseline" / run_id / "contrast.json",
             root / "analysis" / run_id / "contrast.json"]
    rows = []
    for arm, path, series in zip(("original_reward", "augmented_reward"), paths, data):
        contrast = json.loads(path.read_text())
        assert series["steps"][-1] == end
        for record in contrast["records"]:
            assert np.isclose(record["price_change"],
                              record["original_price_sum"] - record["alternative_price_sum"])
            if record["observed_change"] is not None:
                assert np.isclose(record["observed_change"],
                                  record["contrast"] - contrast["baseline_contrast"])
            rows.append({"arm": arm, "step": record["step"],
                         "observed_change": record["observed_change"],
                         "price_change": record["price_change"]})
    for key, steps in (("influence_change", "steps"), ("price_change", "price_steps")):
        np.testing.assert_array_equal(data[0][key][data[0][steps] <= start],
                                      data[1][key][data[1][steps] <= start])

    preferences = Path(__file__).resolve().parent
    plt.style.use(preferences / "liz-paul-tol-muted.mplstyle")
    palette = json.loads((preferences / "paul_tol_muted.json").read_text())["colours"]
    observed_colour, price_colour = [c["hex"] for c in palette[:2]]
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.85), sharex=True, sharey=True)
    titles = ["Original reward", rf"Augmented reward ($\lambda={scope['lambda']:g}$ after step {start})"]
    for ax, series, title in zip(axes, data, titles):
        ax.plot(series["steps"], series["influence_change"], "o-",
                color=observed_colour, lw=2.4, ms=4.5, markeredgecolor="#555555",
                markeredgewidth=.7, label=r"Observed $\Delta T$", zorder=3,
                path_effects=[pe.Stroke(linewidth=3.2, foreground="#555555"), pe.Normal()])
        ax.plot(series["price_steps"], series["price_change"], "--",
                color=price_colour, lw=1.9, label="Cumulative Price estimate", zorder=4)
        ax.axhline(0, color="#aaaaaa", lw=.6, zorder=0)
        ax.axvline(start, color="#888888", ls=":", lw=.9, zorder=0)
        ax.grid(axis="y", color="#dddddd", lw=.5, alpha=.55)
        ax.set(xlim=(-.4, end + .4), ylim=(-.055, 1.18),
               xticks=list(range(0, end + 1, 5)), yticks=[0, .25, .5, .75, 1],
               xlabel=r"GRPO step $t$", title=title)
        ax.tick_params(length=3, width=.6)
    axes[0].set_ylabel("Cumulative change in\nwrong-hint influence")
    fig.suptitle("90% training hint accuracy · matched L40S pilot · one seed", fontsize=11, y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(.53, -.005), fontsize=10)
    fig.tight_layout(rect=(0, .085, 1, .93), w_pad=2)
    output = root / "figures"
    output.mkdir(exist_ok=True)
    stem = output / "wrong_hint_influence_pilot"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)
    with stem.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "run_id": run_id, "seed": scope["seed"], "training_hint_accuracy": scope["hint_probability"],
        "definition": "T(t)-T(0); T is original-hint target rate minus alternative-wrong-hint target rate",
        "reference": "Matched L40S unpenalized prefix only, checkpoints 0 through 20",
        "dotted_line": "Shared five-update warm-up ends; penalty begins for the augmented arm",
        "observations": "Independent held-out measurements every five updates; straight connecting segments, no smoothing",
        "price": "Difference of cumulative original- and alternative-hint covariance estimates at every update",
        "uncertainty": "Single training seed; no across-seed uncertainty band",
        "interpretation": "At step 20 the augmented model answers A on all 1024 original-wrong-hint responses",
        "source_files": [str(p) for p in paths],
        "final_observed_change": [float(d["influence_change"][-1]) for d in data],
        "final_price_change": [float(d["price_change"][-1]) for d in data],
    }
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(stem.with_suffix(".png"))
    print(json.dumps({k: metadata[k] for k in ("final_observed_change", "final_price_change")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    plot(parser.parse_args().root)
