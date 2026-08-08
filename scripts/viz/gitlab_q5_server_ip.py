"""GitLab drift case study Q5: 'Could the change be seen in the destination IP
(i.e. did the server move)?' -> NO.

The destination server IP and ASN are constant across the whole year, including
the w35 collapse: effectively one dual-stack CESNET host (IPv4 147.32.232.218 +
IPv6 2001:718:2:2908::218, both .218) in ASN 2852. A negligible Cisco-Umbrella IP
(146.112.29.88, ASN 36692) shows up in a single DNS-redirected flow, not a move.
This is a same-host software/config upgrade, invisible to endpoint/ASN monitors -
unlike firefox-settings / xiaomi-tracking, which DID show an ASN cutover.

Panel (a): per-week DST_IP composition (the two .218 addresses collapsed into one
"CESNET server" bar, plus the tiny Umbrella sliver) with per-week F1 overlaid ->
one server all year; the F1 collapse at w35 has no matching IP/ASN change.
Panel (b): IPv4 vs IPv6 share per week (frac_ipv4) -> IPv6 present early, ->0 after
w36. A minor client-side correlate, explicitly not the cause of the collapse.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CACHE = "docs/drift_case_studies/_cache"
OUT = "docs/drift_case_studies/gitlab_q5_server_ip.png"

plt.rcParams.update({"font.size": 11, "axes.titlesize": 13})

CESNET_SERVER = "CESNET server 147.32.232.218 (v4+v6), ASN 2852"
UMBRELLA = "Cisco Umbrella 146.112.29.88 (ASN 36692)"
COL_SERVER = "#1f5f8b"
COL_UMBRELLA = "#c0392b"

# ---------------------------------------------------------------- data
flows = pd.read_parquet(
    f"{CACHE}/gitlab_allweeks.parquet", columns=["week", "DST_IP"]
)
# collapse the two .218 (v4 + v6) into one server; everything else -> Umbrella
is_server = flows["DST_IP"].isin(["147.32.232.218", "2001:718:2:2908::218"])
flows["server_class"] = flows["DST_IP"].where(~is_server, CESNET_SERVER)
flows.loc[~is_server, "server_class"] = UMBRELLA

comp = (
    flows.groupby("week")["server_class"].value_counts(normalize=True)
    .unstack(fill_value=0.0)
    .reindex(columns=[CESNET_SERVER, UMBRELLA], fill_value=0.0)
    .sort_index()
)
weeks = comp.index.values

stats = pd.read_csv(f"{CACHE}/gitlab_weekly_stats.csv").sort_values("week")
f1 = stats.dropna(subset=["F1"])  # w16 = source/training week has no F1

# ================================================================ figure
fig, (axA, axB) = plt.subplots(2, 1, figsize=(11, 8.4), sharex=True)

# ---- panel (a): server composition + F1 --------------------------------
axA.bar(weeks, comp[CESNET_SERVER], width=0.85, color=COL_SERVER,
        label=CESNET_SERVER, zorder=2)
axA.bar(weeks, comp[UMBRELLA], bottom=comp[CESNET_SERVER], width=0.85,
        color=COL_UMBRELLA, label=UMBRELLA, zorder=2)

# F1 overlaid on a twin axis
axF = axA.twinx()
axF.plot(f1["week"], f1["F1"], "-o", color="k", ms=4, lw=1.6, zorder=4,
         label="per-class F1")
axF.set_ylabel("per-class F1")
axF.set_ylim(-0.03, 1.05)

# collapse marker
axA.axvline(35, color="k", ls="--", lw=1.6, zorder=3)
axF.annotate(
    "F1 collapse at w35\nsame server, same ASN 2852\nacross the collapse ->\nnot a migration",
    xy=(35, 0.30), xytext=(40, 0.55),
    ha="left", va="center", fontsize=9.5, color="k",
    arrowprops=dict(arrowstyle="->", color="k", lw=1.5),
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.5", alpha=0.9),
)

axA.set_ylabel("share of flows (DST_IP)")
axA.set_ylim(0, 1.0)
axA.set_xlim(-1, 53)
axA.set_title("(a) one destination server all 52 weeks - no IP/ASN change at the collapse")
axA.grid(True, axis="y", alpha=0.3)
# combined legend
h1, l1 = axA.get_legend_handles_labels()
h2, l2 = axF.get_legend_handles_labels()
axA.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.5, framealpha=0.9)

# ---- panel (b): IPv4 vs IPv6 share -------------------------------------
axB.bar(stats["week"], stats["frac_ipv4"], width=0.85, color="#2e7d32",
        label="IPv4 (147.32.232.218)", zorder=2)
axB.bar(stats["week"], 1.0 - stats["frac_ipv4"], bottom=stats["frac_ipv4"],
        width=0.85, color="#8e44ad", label="IPv6 (2001:718:2:2908::218)", zorder=2)

axB.axvline(36, color="k", ls=":", lw=1.4, zorder=3)
axB.annotate(
    "IPv6 present early (~30-50% of flows), -> ~0 after w36\n"
    "minor client-side correlate - NOT the cause of the collapse",
    xy=(36, 0.5), xytext=(20, 0.28),
    ha="center", va="center", fontsize=9.5, color="k",
    arrowprops=dict(arrowstyle="->", color="k", lw=1.4),
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.5", alpha=0.9),
)

axB.set_xlabel("dataset week (2022)")
axB.set_ylabel("share of flows")
axB.set_ylim(0, 1.0)
axB.set_xlim(-1, 53)
axB.set_title("(b) IPv4 vs IPv6 client-side share (destination host unchanged)")
axB.grid(True, axis="y", alpha=0.3)
axB.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

fig.suptitle(
    "GitLab: did the server move?  No - constant destination IP / ASN 2852 across the year",
    fontsize=14, y=0.995,
)
# text takeaway contrasting with CDN/endpoint-migration cases
fig.text(
    0.5, 0.005,
    "Takeaway: gitlab teleports with a constant destination IP/ASN - a same-host "
    "upgrade, invisible to any endpoint- or ASN-based monitor\n"
    "(contrast firefox-settings / xiaomi-tracking, which DID show an ASN cutover).",
    ha="center", va="bottom", fontsize=9.5, style="italic", color="0.25",
)

fig.tight_layout(rect=[0, 0.045, 1, 0.975])
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print("wrote", OUT)
