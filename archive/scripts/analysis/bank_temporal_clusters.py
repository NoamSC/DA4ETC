#!/usr/bin/env python
"""BANK TEMPORAL CLUSTERS: for ~10 applications that jumped multiple times, take
the MEDIC+CE accumulated label bank we build for that application, PCA it to 2D,
and colour each bank sample by the WEEK it was collected. If the bank's clusters
separate temporally (each blob ~ one collection-week range), it supports the
hypothesis that a multi-jump application's accumulated bank pools distinct drift
regimes -> a single-centroid (Mahalanobis) head is mis-specified.

Bank = MEDIC targeted bank on the CE embedder (results/inference_auditfix/
week_16_vanilla_bs64), reconstructed EXACTLY as arcface_maintenance.prep_targeted /
bank_multimodality.build_banks: for each BBSE-flagged week w (R_corr>THR &
Ntrue>=N_MIN), up to K=10 class-c embeddings, accumulated over weeks 17..52, each
tagged with its originating week.

Per application: PCA-2 scatter coloured by week + jump weeks marked. Quantitative
temporal-separation score = eta^2 of originating-week explained by KMeans cluster
membership (k = GMM-BIC #modes); eta^2 -> 1 means clusters ARE the weeks.

Outputs 10 individual figures (figs/critics/bank_temporal/app_<c>.png) + one
contact-sheet grid (figs/critics/fig_bank_temporal_clusters.png) + a json summary.
"""
import os, sys, json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "scripts/analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

# reuse the proven bank/jump machinery
import bank_multimodality as BM

CE_DIR = os.path.join(_ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
PANEL  = BM.PANEL
THR, N_MIN, K, WEEKS, SEED = BM.THR, BM.N_MIN, BM.K, BM.WEEKS, BM.SEED
N_APPS = 10
OUT_DIR = os.path.join(_ROOT, "figs/critics/bank_temporal")
GRID_FIG = os.path.join(_ROOT, "figs/critics/fig_bank_temporal_clusters.png")
OUT_JSON = os.path.join(_ROOT, "results/critics/bank_temporal_clusters.json")


def n_modes_bic(Z):
    n = len(Z)
    bics, ks = [], []
    for k in range(1, min(4, n // 8) + 1):
        try:
            g = GaussianMixture(k, covariance_type="full", random_state=SEED,
                                reg_covar=1e-4).fit(Z)
            bics.append(g.bic(Z)); ks.append(k)
        except Exception:
            break
    return int(ks[int(np.argmin(bics))]) if bics else 1


def eta2_week_by_cluster(week, cl):
    """Fraction of originating-week variance explained by cluster membership."""
    week = week.astype(float)
    grand = week.mean()
    ss_tot = ((week - grand) ** 2).sum()
    if ss_tot <= 0:
        return float("nan")
    ss_bet = 0.0
    for k in np.unique(cl):
        wk = week[cl == k]
        ss_bet += len(wk) * (wk.mean() - grand) ** 2
    return float(ss_bet / ss_tot)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    # jumps + flagged weeks (identical rule to bank_multimodality)
    P = np.load(PANEL, allow_pickle=True)
    wn = P["week_nums"]; R = P["R_corr"]; Nt = P["Ntrue"]; F1t = P["F1_true"]
    row_of = {int(wn[i]): i for i in range(len(wn))}
    rows = [row_of[w] for w in WEEKS]
    flagged = {c: set(w for w in WEEKS
                      if R[row_of[w], c] > THR and Nt[row_of[w], c] >= N_MIN)
               for c in range(180)}
    njumps, jumpwks = {}, {}
    for c in range(180):
        nj, jw = BM.count_jumps(F1t[rows, c], WEEKS)
        njumps[c] = nj; jumpwks[c] = jw

    # build CE banks for all apps once (reuse machinery), then pick the top multi-jumpers
    print("[bank] building CE (MEDIC-targeted) banks ...", flush=True)
    banks_e, banks_w = BM.build_banks(CE_DIR, flagged)

    # candidates: multi-jump apps with a usable bank, ranked by (#jumps, bank size)
    cand = [c for c in range(180) if njumps[c] >= 2 and c in banks_e and len(banks_e[c]) >= 20]
    cand.sort(key=lambda c: (njumps[c], len(banks_e[c])), reverse=True)
    chosen = cand[:N_APPS]
    if len(chosen) < N_APPS:  # backfill with best single-jumpers if needed
        extra = [c for c in range(180) if c not in chosen and c in banks_e
                 and len(banks_e[c]) >= 20]
        extra.sort(key=lambda c: (njumps[c], len(banks_e[c])), reverse=True)
        chosen += extra[:N_APPS - len(chosen)]
    print(f"[pick] {len(chosen)} apps: {[(c, njumps[c], len(banks_e[c])) for c in chosen]}", flush=True)

    summary = {"experiment": "bank_temporal_clusters", "embedder": "ce_vanilla",
               "K": K, "thr": THR, "n_min": N_MIN, "apps": {}}
    panels = []
    for c in chosen:
        E = banks_e[c]; W = banks_w[c]
        d = min(10, len(E) - 1)
        Zhi = PCA(n_components=d, random_state=SEED).fit_transform(E)
        Z2 = Zhi[:, :2]
        km = n_modes_bic(Zhi)
        cl = KMeans(km, n_init=10, random_state=SEED).fit_predict(Zhi) if km >= 2 \
            else np.zeros(len(E), int)
        eta2 = eta2_week_by_cluster(W, cl)
        summary["apps"][str(c)] = dict(n_jumps=int(njumps[c]), jump_weeks=jumpwks[c],
                                       bank_n=int(len(E)), n_modes=int(km),
                                       eta2_week_by_cluster=eta2,
                                       weeks_present=sorted(int(x) for x in np.unique(W)))
        panels.append((c, Z2, W, eta2, km))

        # individual figure
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        sc = ax.scatter(Z2[:, 0], Z2[:, 1], c=W, cmap="viridis", s=42,
                        edgecolor="k", linewidth=0.3)
        cb = plt.colorbar(sc, ax=ax); cb.set_label("originating week")
        ax.set_title(f"app {c}: MEDIC+CE bank (PCA-2), coloured by week\n"
                     f"{njumps[c]} jumps @ {jumpwks[c]}  |  bank n={len(E)}  |  "
                     f"{km} modes  |  temporal sep eta^2={eta2:.2f}", fontsize=10)
        ax.set_xlabel("PC-1"); ax.set_ylabel("PC-2"); ax.grid(alpha=0.25)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"app_{c}.png"), dpi=140)
        plt.close(fig)

    # contact sheet
    ncol = 5; nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.7 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (c, Z2, W, eta2, km) in zip(axes, panels):
        sc = ax.scatter(Z2[:, 0], Z2[:, 1], c=W, cmap="viridis", s=20,
                        edgecolor="k", linewidth=0.2)
        ax.set_title(f"app {c}: {njumps[c]} jumps, {km} modes, eta^2={eta2:.2f}",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("MEDIC+CE label bank per multi-jump app (PCA-2, colour=collection week): "
                 "do clusters split temporally?", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(GRID_FIG, dpi=135); plt.close(fig)

    # aggregate signal
    e = np.array([summary["apps"][str(c)]["eta2_week_by_cluster"] for c in chosen], float)
    summary["mean_eta2"] = float(np.nanmean(e))
    summary["median_eta2"] = float(np.nanmedian(e))
    summary["n_apps_eta2_ge_0.5"] = int(np.nansum(e >= 0.5))
    json.dump(summary, open(OUT_JSON, "w"), indent=2)
    print(f"[done] mean eta^2={summary['mean_eta2']:.3f} "
          f"({summary['n_apps_eta2_ge_0.5']}/{len(chosen)} apps >=0.5); "
          f"figs -> {OUT_DIR}/app_*.png + {GRID_FIG}")


if __name__ == "__main__":
    main()
