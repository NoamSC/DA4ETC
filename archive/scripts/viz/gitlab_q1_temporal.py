"""GitLab drift case study Q1: 'Was it a step in time?' -> yes, permanent step w34->35.

Panel (a): weekly per-class F1 across all study weeks, contrasting the permanent
collapse at w35 (never recovers) with the transient one-week dip at w23 (recovers).
Panel (b): per-day median flow DURATION over the onset window (Aug 15 - Sep 10 2022),
showing the cliff from ~297s to ~5s around Aug 27-28, bracketed by GitLab 15.3.1/15.3.2.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

CACHE = "docs/drift_case_studies/_cache"
OUT = "docs/drift_case_studies/gitlab_q1_temporal.png"

plt.rcParams.update({"font.size": 11, "axes.titlesize": 13})

# ---------------------------------------------------------------- panel (a) data
stats = pd.read_csv(f"{CACHE}/gitlab_weekly_stats.csv")
f1 = stats.dropna(subset=["F1"])  # drops w16 (source/training week)

# ---------------------------------------------------------------- panel (b) data
flows = pd.read_parquet(
    f"{CACHE}/gitlab_allweeks.parquet", columns=["TIME_FIRST", "DURATION"]
)
flows["date"] = pd.to_datetime(flows["TIME_FIRST"]).dt.normalize()
lo, hi = pd.Timestamp("2022-08-15"), pd.Timestamp("2022-09-10")
win = flows[(flows["date"] >= lo) & (flows["date"] <= hi)]
daily = win.groupby("date")["DURATION"].median()

# ================================================================ figure
fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 5.2))

# ---- panel (a) ---------------------------------------------------------
axA.plot(f1["week"], f1["F1"], "-o", color="#1f5f8b", ms=5, lw=1.6, zorder=3)

# pre-week-10 shading (old exporter / different sensor, not gitlab drift)
axA.axvspan(-0.5, 9.5, color="0.85", alpha=0.6, zorder=0)
axA.text(
    4.5, 0.055, "pre-week-10:\nold exporter\n(different sensor)",
    ha="center", va="bottom", fontsize=8.5, color="0.35", style="italic",
)

# permanent step at w35 (never recovers)
axA.axvline(35, color="#c0392b", ls="--", lw=1.8, zorder=2)
axA.annotate(
    "permanent step\n(never recovers)\n0.969 -> 0.394 -> 0.000",
    xy=(35, 0.20), xytext=(42, 0.42),
    ha="center", fontsize=9, color="#c0392b",
    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.5),
)

# transient dip at w23 (recovers at w24)
axA.annotate(
    "transient dip\n(recovers)\n0.506 -> 0.922",
    xy=(23, 0.506), xytext=(23, 0.14),
    ha="center", fontsize=9, color="#2e7d32",
    arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.5),
)

axA.set_xlabel("dataset week (2022)")
axA.set_ylabel("per-class F1")
axA.set_title("(a) GitLab F1: a permanent step, not a blip")
axA.set_ylim(-0.03, 1.05)
axA.set_xlim(-1, 53)
axA.grid(True, alpha=0.3)

# ---- panel (b) ---------------------------------------------------------
axB.plot(daily.index, daily.values, "-o", color="#1f5f8b", ms=5, lw=1.6, zorder=3)

# onset shading Aug 27-28
axB.axvspan(
    pd.Timestamp("2022-08-27"), pd.Timestamp("2022-08-28"),
    color="#c0392b", alpha=0.15, zorder=0,
)
axB.text(
    pd.Timestamp("2022-08-27T12:00:00"), 260, "onset\nAug 27-28",
    ha="center", va="top", fontsize=8.5, color="#c0392b",
)

# GitLab release markers
for day, lab in [("2022-08-22", "GitLab 15.3.1"), ("2022-08-30", "GitLab 15.3.2")]:
    ts = pd.Timestamp(day)
    axB.axvline(ts, color="0.4", ls=":", lw=1.4, zorder=1)
    axB.text(
        ts, 285, lab, rotation=90, va="top", ha="right",
        fontsize=8.5, color="0.35",
    )

axB.set_xlabel("day (2022)")
axB.set_ylabel("per-day median DURATION (s)")
axB.set_title("(b) flow duration cliff: ~297 s -> ~5 s")
axB.grid(True, alpha=0.3)
axB.xaxis.set_major_locator(mdates.DayLocator(interval=3))
axB.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.autofmt_xdate(rotation=45, ha="right")

fig.suptitle(
    "GitLab: was it a step in time?  Yes - a permanent step at week 34->35",
    fontsize=14, y=1.00,
)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print("wrote", OUT)
