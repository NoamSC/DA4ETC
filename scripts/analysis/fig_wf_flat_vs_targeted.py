"""Figure: FLAT vs TARGETED on WF TemporalDrift, both metrics, over the timeline.

Reads results/critics/wf_flat_vs_targeted.json.
Left  : all-102 present-class macro-F1 (untouched/targeted/flat) vs day.
Right : drifted-set macro-F1 (restricted to detector-flagged websites) vs day.
Bottom annotation: flagged fraction per day (sparse -> broad) + T-F delta.
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FWD = ["day14", "day30", "day90", "day150", "day270"]

res = json.load(open(_root / "results/critics/wf_flat_vs_targeted.json"))
d = res["days"]
days = [d[s]["day"] for s in FWD]
frac = [d[s]["flagged_frac"] for s in FWD]


def col(metric, arm):
    return [d[s][arm][metric] for s in FWD]


fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
titles = ["all-102 present-class Macro-$F_1$",
          "drifted-set Macro-$F_1$ (detector-flagged websites)"]
for ax, metric, title in zip(axes, ["all102", "drifted"], titles):
    ax.plot(days, col(metric, "untouched"), "-", color="#c0392b", lw=1.9,
            marker="o", ms=5, label="Untouched (deployed)")
    ax.plot(days, col(metric, "flat"), "--", color="#2980b9", lw=2.0,
            marker="s", ms=5, label="Flat (matched budget)")
    ax.plot(days, col(metric, "targeted"), "-", color="#145a32", lw=2.3,
            marker="^", ms=6, label="Targeted (Ours)")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Days since training")
    ax.grid(alpha=0.3)
    # annotate flagged fraction along the top
    for x, f in zip(days, frac):
        ax.annotate(f"{f*100:.0f}%", (x, ax.get_ylim()[1]), fontsize=7,
                    color="#555", ha="center", va="bottom")
    ax.legend(fontsize=9, loc="lower left", framealpha=0.9)
axes[0].set_ylabel("Macro-$F_1$")

fig.suptitle("WF TemporalDrift: flat vs detector-targeted repair "
             "(matched budget)  —  % = fraction of 102 websites flagged (sparse→broad)",
             fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.96])
out = _root / "figs/wf_temporal/fig_wf_flat_vs_targeted.png"
plt.savefig(out, dpi=200)
print(f"saved {out}")
