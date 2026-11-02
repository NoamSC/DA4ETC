"""Publication-quality figures comparing per-application flip controllers.

Reconstructs the winning arbiter policy (A) and the per-app oracle from the
shared harness, then renders 4 clean figures to
results/critics_repro/flip/perapp/figs/.

Run:
    PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
    $PY scripts/scratch/flip_controller/perapp_figs.py
"""
import os
import importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------------------------------------------------------- load harness
spec = importlib.util.spec_from_file_location(
    "perapp_shared",
    "/home/anatbr/students/noamshakedc/da4etc/scripts/scratch/flip_controller/perapp_shared.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

D = ps.load_perapp()
WEEKS = D["weeks"]                     # 17..52
N_APP = 180
elig = D["eligible"].astype(bool)
elig_idx = np.where(elig)[0]

OUT = "/home/anatbr/students/noamshakedc/da4etc/results/critics_repro/flip/perapp/figs"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- colours
C_BASE = "#8a8a8a"          # gray baselines
C_CTRL = "#2c7fb8"          # controllers (one colour)
C_ARB = "#08519c"           # arbiter emphasis
C_ORACLE = "#d94801"        # oracle / ceiling (distinct capped colour)
C_STATIC = "#7a7a7a"
C_MEDIC = "#54278f"
GLOBAL_FLIP_WEEK = 36

# ============================================================================
# reconstruct policy A : disagreement arbiter
#   flip app a at FIRST week where disagree_medic_winrate[a,w] > 0.5+0.10
#   sustained h=1 (single confirming week). NaN weeks HELD (skip, no reset).
#   commit-once, causal.
# ============================================================================
def arbiter_policy(data, thresh=0.60, h=1):
    wr = data["disagree_medic_winrate"]
    weeks = data["weeks"]
    n = len(weeks)
    pol = {}
    for a in elig_idx:
        pol[int(a)] = None
        run = 0
        for wi in range(n):
            v = wr[a, wi]
            if np.isnan(v):
                continue                      # HOLD: NaN week neither confirms nor resets
            if v > thresh:
                run += 1
                if run >= h:
                    pol[int(a)] = int(weeks[wi])
                    break
            else:
                run = 0
    return pol

POL_A = arbiter_policy(D, thresh=0.60, h=1)

# ---------------------------------------------------------------- oracle (raw)
oracle_raw, oracle_smooth = ps._get_oracles(D)

# ---------------------------------------------------------------- verify scores
r_A = ps.score_policy(POL_A, data=D)
print(f"[verify] arbiter macro-area = {r_A['macro_area']:.4f} "
      f"(target ~0.7969), n_flipped={r_A['n_flipped']}, "
      f"mean_flip_week_error={r_A['mean_flip_week_error']:.2f}")

# ---------------------------------------------------------------- served curves
# per-app served F1 curve for a given policy (support-aware, matches scoring)
sf = D["static_f1_score"]
mf = D["medic_f1_score"]
sup = D["support"]

def served_curves(pol):
    out = {}
    for a in elig_idx:
        out[a] = ps._served_f1_curve(sf[a], mf[a], pol.get(int(a), None),
                                     WEEKS, sup[a])
    return out

def macro_per_week(curves):
    """macro-F1 over apps, per week (nanmean over eligible apps)."""
    mat = np.vstack([curves[a] for a in elig_idx])   # (n_elig, n_weeks)
    return np.nanmean(mat, axis=0)

pol_static = {int(a): None for a in elig_idx}
pol_medic = {int(a): int(WEEKS[0]) for a in elig_idx}

cv_static = served_curves(pol_static)
cv_medic = served_curves(pol_medic)
cv_arb = served_curves(POL_A)
cv_oracle = served_curves(oracle_raw)

mpw_static = macro_per_week(cv_static)
mpw_medic = macro_per_week(cv_medic)
mpw_arb = macro_per_week(cv_arb)
mpw_oracle = macro_per_week(cv_oracle)

# ============================================================================
# FIGURE 1 : horizontal bars, macro-F1 area
# ============================================================================
def fig_bars():
    rows = [
        ("always-static", 0.7400, C_BASE, False),
        ("always-MEDIC", 0.6898, C_BASE, False),
        ("best global flip", 0.7651, C_BASE, False),
        ("B: conf-gap", 0.7924, C_CTRL, False),
        ("D: committee", 0.7933, C_CTRL, False),
        ("C: CUSUM", 0.7967, C_CTRL, False),
        ("A: arbiter", 0.7969, C_ARB, False),
        ("per-app oracle", 0.8194, C_ORACLE, True),
    ]
    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    y = np.arange(len(rows))
    # shaded band between always-MEDIC and oracle
    ax.axvspan(0.6898, 0.8194, color=C_ORACLE, alpha=0.06, zorder=0)
    bars = ax.barh(y, vals, color=cols, edgecolor="white", height=0.68, zorder=3)
    for yi, (v, lab) in enumerate(zip(vals, labels)):
        ax.text(v + 0.0015, yi, f"{v:.4f}", va="center", ha="left",
                fontsize=8.5, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0.66, 0.845)
    ax.set_xlabel("macro-F1 area (weeks 17-52)", fontsize=10)
    ax.set_title("Per-app flip: macro-F1 area (wks 17-52)", fontsize=11, weight="bold")
    ax.axvline(0.6898, color=C_BASE, ls=":", lw=1, zorder=1)
    ax.axvline(0.8194, color=C_ORACLE, ls=":", lw=1, zorder=1)
    legend = [
        Patch(fc=C_BASE, label="baseline"),
        Patch(fc=C_CTRL, label="controller (B/C/D)"),
        Patch(fc=C_ARB, label="arbiter (A, winner)"),
        Patch(fc=C_ORACLE, label="per-app oracle (ceiling)"),
    ]
    ax.legend(handles=legend, fontsize=7.5, loc="lower right", framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_perapp_bars.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p

# ============================================================================
# FIGURE 2 : dispersion of oracle crossover weeks
# ============================================================================
def fig_dispersion():
    flip_weeks = [oracle_raw[int(a)] for a in elig_idx if oracle_raw[int(a)] is not None]
    n_never_raw = sum(1 for a in elig_idx if oracle_raw[int(a)] is None)
    n_never_smooth = sum(1 for a in elig_idx if oracle_smooth[int(a)] is None)
    n_flip = len(flip_weeks)
    n_elig = len(elig_idx)
    pct_never_smooth = 100.0 * n_never_smooth / n_elig

    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    bins = np.arange(WEEKS.min() - 0.5, WEEKS.max() + 1.5, 1)
    counts, _, _ = ax.hist(flip_weeks, bins=bins, color=C_CTRL, edgecolor="white",
                           alpha=0.9, zorder=3,
                           label=f"apps that flip (raw oracle, n={n_flip})")

    # cap the y-axis at the flip distribution so it stays readable; the
    # never-flip bar is drawn broken (capped) with its true count annotated.
    flip_ymax = max(counts.max(), 1)
    cap = flip_ymax * 1.18
    ax.set_ylim(0, cap)

    never_x = WEEKS.min() - 2.6
    bw = 2.0
    ax.bar([never_x], [cap], width=bw, color=C_ORACLE, edgecolor="white",
           zorder=3, label=f"NEVER flip (raw n={n_never_raw})")
    # broken-bar hatch marks near the cap
    ax.plot([never_x - bw/2, never_x + bw/2], [cap * 0.93, cap * 0.90],
            color="white", lw=2.2, zorder=4)
    ax.plot([never_x - bw/2, never_x + bw/2], [cap * 0.97, cap * 0.94],
            color="white", lw=2.2, zorder=4)
    # callout to the right of the bar, in the empty upper-left region
    ax.annotate(f"{n_never_raw} apps NEVER flip\n({n_never_smooth} smoothed,\n~{pct_never_smooth:.0f}% of eligible)",
                xy=(never_x + bw/2, cap * 0.72), xytext=(WEEKS.min() + 0.5, cap * 0.80),
                ha="left", va="top", fontsize=8.5, color=C_ORACLE, weight="bold",
                arrowprops=dict(arrowstyle="->", color=C_ORACLE, lw=1.3), zorder=6)

    # global flip line
    ax.axvline(GLOBAL_FLIP_WEEK, color="black", ls="--", lw=1.6, zorder=4)
    ax.text(GLOBAL_FLIP_WEEK + 0.5, cap * 0.60,
            f"best GLOBAL flip\n(week {GLOBAL_FLIP_WEEK})\nmisfits the spread",
            ha="left", va="top", fontsize=8.5, weight="bold")

    ax.set_xlabel("per-app oracle crossover week", fontsize=10)
    ax.set_ylabel("number of apps", fontsize=10)
    ax.set_title("Per-app crossovers are dispersed; a single global flip cannot fit them",
                 fontsize=10, weight="bold")
    ax.set_xlim(never_x - bw/2 - 0.8, WEEKS.max() + 1)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.92)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_perapp_dispersion.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p

# ============================================================================
# FIGURE 3 : served macro-F1 trajectory (hero)
# ============================================================================
def fig_hero():
    a_static = float(np.nanmean(mpw_static))
    a_medic = float(np.nanmean(mpw_medic))
    a_arb = float(np.nanmean(mpw_arb))
    a_oracle = float(np.nanmean(mpw_oracle))

    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    # oracle envelope shaded to static (headroom)
    ax.fill_between(WEEKS, mpw_static, mpw_oracle, color=C_ORACLE, alpha=0.07, zorder=0)
    ax.plot(WEEKS, mpw_static, color=C_STATIC, lw=1.8, ls="-",
            label=f"always-static  ({a_static:.3f})")
    ax.plot(WEEKS, mpw_medic, color=C_MEDIC, lw=1.8, ls="-",
            label=f"always-MEDIC  ({a_medic:.3f})")
    ax.plot(WEEKS, mpw_oracle, color=C_ORACLE, lw=2.0, ls=":",
            label=f"per-app oracle envelope  ({a_oracle:.3f})")
    ax.plot(WEEKS, mpw_arb, color=C_ARB, lw=2.4, ls="-",
            label=f"per-app arbiter (A)  ({a_arb:.3f})")

    ax.set_xlabel("week", fontsize=10)
    ax.set_ylabel("served macro-F1", fontsize=10)
    ax.set_title("Per-app arbiter rides static early, flips per app, tracks the oracle envelope",
                 fontsize=10, weight="bold")
    ax.set_xlim(WEEKS.min(), WEEKS.max())
    ax.legend(fontsize=8.5, loc="lower left", framealpha=0.92,
              title="method (macro-F1 area)", title_fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_perapp_hero.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p

# ============================================================================
# FIGURE 4 : flip-timing scatter (arbiter vs oracle)
# ============================================================================
def fig_timing():
    both_x, both_y = [], []          # both flip
    false_flips = []                 # oracle=never, arbiter flips (x-margin)
    missed = []                      # oracle flips, arbiter=never (y-margin)
    for a in elig_idx:
        of = oracle_raw[int(a)]
        pf = POL_A.get(int(a), None)
        if of is not None and pf is not None:
            both_x.append(of); both_y.append(pf)
        elif of is None and pf is not None:
            false_flips.append(pf)
        elif of is not None and pf is None:
            missed.append(of)

    both_x = np.array(both_x, float); both_y = np.array(both_y, float)
    err = float(np.mean(np.abs(both_x - both_y))) if len(both_x) else np.nan

    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    lo, hi = WEEKS.min() - 3, WEEKS.max() + 1
    ax.plot([lo, hi], [lo, hi], color="black", ls="--", lw=1, alpha=0.6, zorder=1,
            label="y = x (perfect timing)")
    # small jitter for overlapping integer points
    rng = np.random.default_rng(0)
    jx = both_x + rng.uniform(-0.25, 0.25, size=both_x.shape)
    jy = both_y + rng.uniform(-0.25, 0.25, size=both_y.shape)
    ax.scatter(jx, jy, s=42, c=C_ARB, alpha=0.7, edgecolor="white", lw=0.5,
               zorder=3, label=f"both flip (n={len(both_x)})")

    # margins
    margin = lo + 1.0
    if false_flips:
        fj = np.array(false_flips, float) + rng.uniform(-0.25, 0.25, size=len(false_flips))
        ax.scatter(np.full(len(false_flips), margin), fj, s=38, c=C_ORACLE,
                   marker="<", alpha=0.8, edgecolor="white", lw=0.4, zorder=3,
                   label=f"oracle=never, arbiter flips (n={len(false_flips)})")
    if missed:
        mj = np.array(missed, float) + rng.uniform(-0.25, 0.25, size=len(missed))
        ax.scatter(mj, np.full(len(missed), margin), s=38, c=C_MEDIC,
                   marker="v", alpha=0.8, edgecolor="white", lw=0.4, zorder=3,
                   label=f"oracle flips, arbiter=never (n={len(missed)})")

    ax.text(0.04, 0.96, f"mean flip-week error = {err:.1f} wk",
            transform=ax.transAxes, ha="left", va="top", fontsize=10, weight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_ARB, alpha=0.9))

    ax.set_xlabel("per-app ORACLE flip week", fontsize=10)
    ax.set_ylabel("per-app ARBITER (A) flip week", fontsize=10)
    ax.set_title("Flip timing: arbiter vs oracle (right set, loose timing)",
                 fontsize=10.5, weight="bold")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.legend(fontsize=7.5, loc="lower right", framealpha=0.92)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_perapp_timing.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p

if __name__ == "__main__":
    p1 = fig_bars()
    p2 = fig_dispersion()
    p3 = fig_hero()
    p4 = fig_timing()
    print("SAVED:")
    for p in (p1, p2, p3, p4):
        print(" ", p)
