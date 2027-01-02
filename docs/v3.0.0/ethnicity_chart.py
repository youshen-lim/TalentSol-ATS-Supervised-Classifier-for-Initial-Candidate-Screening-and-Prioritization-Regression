"""Draw the selection rate by Ethnicity for the saved model and the baseline.

The notebook's own chart shows the baseline and a comparison model, not the saved model.
This script draws the saved model from the run's output files. It trains nothing.

Usage: python ethnicity_chart.py RUN_FOLDER OUTPUT.png
RUN_FOLDER is the unzipped run output from the GitHub release. Needs pandas and matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

run, output = Path(sys.argv[1]), sys.argv[2]
arms = pd.read_csv(run / "fairness" / "arms_groups.csv")
saved = arms[(arms["arm"] == "reweighted") & (arms["attribute"] == "Ethnicity")].set_index("group")
base = pd.read_csv(run / "fairness" / "groups_main.csv")
base = base[base["attribute"] == "Ethnicity"].set_index("group")
assert set(saved.index) == set(base.index) and len(saved) == 21
saved = saved.sort_values(["selection_rate", "n"])
base = base.loc[saved.index]
assert (saved["n"] == base["n"]).all()
overall = (saved["selection_rate"] * saved["n"]).sum() / saved["n"].sum()

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED})
fig, ax = plt.subplots(figsize=(9, 8.2), facecolor="white")
y = [i + 0.17 for i in range(len(saved))]        # saved model: upper line of each row
y_base = [i - 0.17 for i in range(len(saved))]   # baseline: lower line, so equal values stay visible
ax.hlines(y, saved["sel_lo"], saved["sel_hi"], color=BLUE, lw=2, alpha=0.45, zorder=2)
ax.scatter(base["selection_rate"], y_base, s=52, marker="D", color=ORANGE, edgecolor="white", lw=1.2, zorder=3,
           label="Baseline")
ax.scatter(saved["selection_rate"], y, s=80, color=BLUE, edgecolor="white", lw=1.2, zorder=4,
           label="Saved model (reweighted), with 95% interval")
ax.vlines(overall, -0.7, len(saved) - 0.45, color=MUTED, lw=1, ls="--", zorder=1)
ax.text(overall, len(saved) - 0.35, f"Saved model, all applicants: {overall:.1%}", ha="center", va="bottom",
        fontsize=9, color=MUTED)
ax.set_yticks(range(len(saved)), [f"{g} ({n})" for g, n in saved["n"].items()], fontsize=10, color=INK)
ax.set_ylim(-0.7, len(saved) + 0.3)
ax.set_xlim(0.3, 1.0)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("Share of the group's applicants selected (number of test applicants in brackets)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0, colors=MUTED)
ax.tick_params(axis="y", labelcolor=INK)
for side in ax.spines.values():
    side.set_visible(False)
fig.suptitle("Selection rate by Ethnicity: saved model and baseline, test rows", x=0.02, ha="left", fontsize=13,
             fontweight="bold")
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.012, 0.962), ncol=2, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.935))
fig.savefig(output, dpi=150, metadata={"Software": None})
