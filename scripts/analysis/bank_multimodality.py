#!/usr/bin/env python
"""BANK MULTIMODALITY: does an application that has drifted ("jumped") multiple
times have a BIMODAL / POLYMODAL embedding distribution in the accumulated label
bank we build for it?

Mechanism under test: the MEDIC / prototype repair ACCUMULATES bought labels into
an ever-growing bank. For a class that jumped multiple times, that bank pools flows
from multiple embedding regimes (pre-jump, between-jumps, post-jump), so its
embeddings should form multiple modes -- which smears a single-Gaussian /
nearest-centroid (Mahalanobis) head. This script quantifies bank multimodality per
class and correlates it with the number of jumps.

Bank reconstruction (matches arcface_maintenance.prep_targeted exactly):
  flag(w,c) := R_corr[w,c] > THR and Ntrue[w,c] >= N_MIN   (BBSE monitor PANEL)
  bank[c]   := for each flagged week w, up to K=10 embeddings of class c present
              that week (deterministic draw), accumulated over weeks 17..52, each
              flow tagged with its originating week.

Multimodality metrics on each class's accumulated bank embeddings:
  * GMM+BIC   : best #components in {1..4}  -> n_modes (>=2 == multimodal)
  * Hartigan dip test on the 1D PC-1 projection -> dip stat, p (p<0.05 multimodal)
  * Sarle bimodality coefficient (BC>0.555 suggests bimodal)
  * regime silhouette: silhouette of bank embeddings labelled by jump-segment
    (measures whether the bank splits cleanly by drift regime -- the direct link)

Then: Spearman(n_modes, n_jumps) and group means by jump bucket {0,1,>=2}.

Run for BOTH embedders (CE vanilla + ArcFace snapshot); the prototype/Maha head
lives on ArcFace, MEDIC's LR on CE.

Usage
  python scripts/analysis/bank_multimodality.py \
     --out_json results/critics/bank_multimodality.json \
     --out_md   results/critics/bank_multimodality.md \
     --out_fig  figs/critics/fig_bank_multimodality.png
  # inline single-app smoke (both embedders):
  python scripts/analysis/bank_multimodality.py --quick_app 36
"""
import os, sys, json, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "scripts/analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings; warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from scipy.stats import skew, kurtosis, spearmanr
import diptest

CE_DIR  = os.path.join(_ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
ARC_DIR = os.path.join(_ROOT, "results/inference_auditfix/week_16_arcface_bs64")
PANEL   = os.path.join(_ROOT, "figs/isolation_w16/isolation_scores_cache.npz")
THR, N_MIN = 0.21595234348064105, 30
K = 10
WEEKS = list(range(17, 53))
N_BANK_MIN = 25          # min accumulated bank size to score a class
DROP = 0.25              # F1_true drop that counts as a jump
JUMP_GAP = 6             # min weeks between two counted jumps
SEED = 42


# ------------------------------------------------------------------ jumps
def count_jumps(f1_traj, weeks_idx):
    """Number of distinct F1 drops >= DROP, >= JUMP_GAP weeks apart. Returns
    (n_jumps, jump_week_positions)."""
    jumps = []
    running_max = -1.0
    last_jump_i = -JUMP_GAP - 1
    for i, v in enumerate(f1_traj):
        if not np.isfinite(v):
            continue
        if v > running_max:
            running_max = v
        if running_max - v >= DROP and (i - last_jump_i) >= JUMP_GAP:
            jumps.append(i)
            last_jump_i = i
            running_max = v            # reset baseline after a jump
    return len(jumps), [int(weeks_idx[i]) for i in jumps]


# ------------------------------------------------------------------ bank build
def build_banks(inf_dir, flagged_weeks):
    """One pass over weeks: accumulate up to K embeddings per flagged (class,week).
    Returns bank_emb[c] (n,600), bank_week[c] (n,)."""
    os.environ["REPAIR_INF_DIR"] = inf_dir
    # fresh import each embedder so INF_DIR is picked up
    import importlib, few_shot_repair_loop as F
    importlib.reload(F)
    bank_emb = {c: [] for c in range(180)}
    bank_wk  = {c: [] for c in range(180)}
    for w in WEEKS:
        emb, lab = F.load_week_embeddings(w)
        for c in range(180):
            if w not in flagged_weeks[c]:
                continue
            ci = np.where(lab == c)[0]
            if len(ci) == 0:
                continue
            r = np.random.RandomState((c * 1000 + w) % (2**31))
            sel = ci[r.choice(len(ci), min(K, len(ci)), replace=False)]
            bank_emb[c].append(emb[sel].astype(np.float64))
            bank_wk[c].append(np.full(len(sel), w))
    out_e, out_w = {}, {}
    for c in range(180):
        if bank_emb[c]:
            out_e[c] = np.vstack(bank_emb[c])
            out_w[c] = np.concatenate(bank_wk[c])
    return out_e, out_w


# ------------------------------------------------------------------ metrics
def multimodality(emb, weeks, jump_weeks):
    """Score one class's accumulated bank."""
    n = len(emb)
    d = min(10, n - 1)
    Z = PCA(n_components=d, random_state=SEED).fit_transform(emb)
    z1 = Z[:, 0]

    # GMM + BIC over 1..4
    bics, gms = [], []
    for k in range(1, min(4, n // 8) + 1):
        try:
            g = GaussianMixture(k, covariance_type="full", random_state=SEED,
                                reg_covar=1e-4).fit(Z)
            bics.append(g.bic(Z)); gms.append(k)
        except Exception:
            break
    n_modes = int(gms[int(np.argmin(bics))]) if bics else 1

    # Hartigan dip on PC-1
    try:
        dip, p_dip = diptest.diptest(z1)
    except Exception:
        dip, p_dip = float("nan"), float("nan")

    # Sarle bimodality coefficient on PC-1
    g1 = float(skew(z1)); k2 = float(kurtosis(z1, fisher=True))
    denom = k2 + 3.0 * (n - 1) ** 2 / max((n - 2) * (n - 3), 1)
    bc = (g1 * g1 + 1.0) / denom if denom > 0 else float("nan")

    # regime silhouette: label each flow by which jump-segment its week falls in
    reg_sil = float("nan"); n_regimes = 1
    if jump_weeks:
        edges = sorted(jump_weeks)
        reg = np.zeros(n, int)
        for e in edges:
            reg += (weeks >= e).astype(int)
        n_regimes = len(np.unique(reg))
        if n_regimes >= 2 and all((reg == r).sum() >= 2 for r in np.unique(reg)):
            try:
                reg_sil = float(silhouette_score(Z, reg))
            except Exception:
                pass
    return dict(n=int(n), n_modes=n_modes, dip=float(dip), p_dip=float(p_dip),
                bimodality_coef=float(bc), regime_silhouette=reg_sil,
                n_regimes=int(n_regimes), multimodal_gmm=bool(n_modes >= 2),
                multimodal_dip=bool(np.isfinite(p_dip) and p_dip < 0.05))


# ------------------------------------------------------------------ driver
def run_embedder(name, inf_dir, flagged_weeks, njumps, jumpwks):
    banks_e, banks_w = build_banks(inf_dir, flagged_weeks)
    per = {}
    for c, emb in banks_e.items():
        if len(emb) < N_BANK_MIN:
            continue
        m = multimodality(emb, banks_w[c], jumpwks[c])
        m["n_jumps"] = int(njumps[c])
        per[c] = m
    return per


def summarize(per):
    cs = sorted(per)
    nj = np.array([per[c]["n_jumps"] for c in cs])
    nm = np.array([per[c]["n_modes"] for c in cs])
    dp = np.array([per[c]["p_dip"] for c in cs])
    bc = np.array([per[c]["bimodality_coef"] for c in cs])
    rs = np.array([per[c]["regime_silhouette"] for c in cs])
    out = {"n_classes_scored": len(cs)}
    if len(cs) >= 4:
        out["spearman_modes_vs_jumps"] = _sp(nj, nm)
        out["spearman_dipNEGlogp_vs_jumps"] = _sp(nj, -np.log10(np.clip(dp, 1e-12, 1)))
        out["spearman_bc_vs_jumps"] = _sp(nj, bc)
    buckets = {}
    for lo, hi, lab in [(0, 0, "0"), (1, 1, "1"), (2, 99, ">=2")]:
        m = (nj >= lo) & (nj <= hi)
        if m.sum():
            buckets[lab] = dict(
                n=int(m.sum()),
                mean_n_modes=float(np.nanmean(nm[m])),
                frac_multimodal_gmm=float(np.mean(nm[m] >= 2)),
                frac_multimodal_dip=float(np.nanmean((dp[m] < 0.05).astype(float))),
                mean_bimodality_coef=float(np.nanmean(bc[m])),
                mean_regime_silhouette=float(np.nanmean(rs[m])),
            )
    out["by_jump_bucket"] = buckets
    return out


def _sp(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 4:
        return {"rho": float("nan"), "p": float("nan")}
    r, p = spearmanr(a[good], b[good])
    return {"rho": float(r), "p": float(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", default="results/critics/bank_multimodality.json")
    ap.add_argument("--out_md",   default="results/critics/bank_multimodality.md")
    ap.add_argument("--out_fig",  default="figs/critics/fig_bank_multimodality.png")
    ap.add_argument("--quick_app", type=int, default=-1,
                    help="score only this app (both embedders) and print; no files")
    args = ap.parse_args()

    P = np.load(PANEL, allow_pickle=True)
    wn = P["week_nums"]; R = P["R_corr"]; Nt = P["Ntrue"]; F1t = P["F1_true"]
    row_of = {int(wn[i]): i for i in range(len(wn))}
    rows = [row_of[w] for w in WEEKS]

    flagged_weeks = {c: set(w for w in WEEKS
                            if R[row_of[w], c] > THR and Nt[row_of[w], c] >= N_MIN)
                     for c in range(180)}
    njumps, jumpwks = {}, {}
    for c in range(180):
        traj = F1t[rows, c]
        nj, jw = count_jumps(traj, WEEKS)
        njumps[c] = nj; jumpwks[c] = jw

    if args.quick_app >= 0:
        c = args.quick_app
        print(f"app {c}: n_jumps={njumps[c]} jump_weeks={jumpwks[c]} "
              f"flagged_weeks={sorted(flagged_weeks[c])}")
        only_c = {k: (flagged_weeks[c] if k == c else set()) for k in range(180)}
        for name, d in [("CE", CE_DIR), ("ArcFace", ARC_DIR)]:
            be, bw = build_banks(d, only_c)
            if c not in be or len(be[c]) < 8:
                print(f"  [{name}] bank too small ({0 if c not in be else len(be[c])})"); continue
            m = multimodality(be[c], bw[c], jumpwks[c])
            print(f"  [{name}] bank_n={m['n']} n_modes(GMM)={m['n_modes']} "
                  f"dip_p={m['p_dip']:.4f} BC={m['bimodality_coef']:.3f} "
                  f"regime_sil={m['regime_silhouette']:.3f} n_regimes={m['n_regimes']}")
        return

    R_out = {"experiment": "bank_multimodality", "K": K, "thr": THR, "n_min": N_MIN,
             "n_bank_min": N_BANK_MIN, "weeks": [WEEKS[0], WEEKS[-1]],
             "embedders": {}}
    per_all = {}
    for name, d in [("ce", CE_DIR), ("arcface", ARC_DIR)]:
        print(f"[{name}] building banks + scoring ...", flush=True)
        per = run_embedder(name, d, flagged_weeks, njumps, jumpwks)
        per_all[name] = per
        R_out["embedders"][name] = {
            "summary": summarize(per),
            "per_class": {str(c): per[c] for c in per},
        }
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        json.dump(R_out, open(args.out_json, "w"), indent=2)   # incremental
        print(f"[{name}] scored {len(per)} classes", flush=True)

    write_md(args.out_md, R_out, njumps, jumpwks)
    make_fig(args.out_fig, per_all, njumps, jumpwks)
    print("[done]", args.out_json, args.out_md, args.out_fig)


def write_md(path, R, njumps, jumpwks):
    L = ["# Bank multimodality vs number of jumps\n",
         f"- K={R['K']}, flag THR={R['thr']:.4f}, N_MIN={R['n_min']}, bank>={R['n_bank_min']}",
         f"- A class's accumulated label bank is multimodal if it pools multiple drift regimes.\n"]
    for name in ("ce", "arcface"):
        s = R["embedders"][name]["summary"]
        L.append(f"## {name} embedder  (scored {s['n_classes_scored']} classes)\n")
        for key in ("spearman_modes_vs_jumps", "spearman_dipNEGlogp_vs_jumps", "spearman_bc_vs_jumps"):
            if key in s:
                L.append(f"- {key}: rho={s[key]['rho']:+.3f} (p={s[key]['p']:.2e})")
        L.append("\n| jump bucket | n | mean #modes | frac multimodal (GMM) | frac dip<0.05 | mean BC | mean regime-silhouette |")
        L.append("|---|---|---|---|---|---|---|")
        for lab, b in R["embedders"][name]["summary"]["by_jump_bucket"].items():
            L.append(f"| {lab} | {b['n']} | {b['mean_n_modes']:.2f} | {b['frac_multimodal_gmm']:.2f} "
                     f"| {b['frac_multimodal_dip']:.2f} | {b['mean_bimodality_coef']:.3f} "
                     f"| {b['mean_regime_silhouette']:.3f} |")
        L.append("")
    L.append("Read: if mean #modes / frac-multimodal / regime-silhouette RISE with jump bucket, "
             "multi-jump classes have polymodal banks -> a single-Gaussian/centroid (Mahalanobis) "
             "head is mis-specified for exactly those classes, supporting the forgetting/windowing fix.")
    open(path, "w").write("\n".join(L))


def make_fig(path, per_all, njumps, jumpwks):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    # (a)+(b) scatter n_jumps vs n_modes per embedder (jitter)
    rng = np.random.default_rng(0)
    for ax, name in zip(axes[:2], ("ce", "arcface")):
        per = per_all.get(name, {})
        if per:
            cs = sorted(per)
            x = np.array([per[c]["n_jumps"] for c in cs]) + rng.normal(0, 0.05, len(cs))
            y = np.array([per[c]["n_modes"] for c in cs]) + rng.normal(0, 0.05, len(cs))
            sz = np.array([per[c]["n"] for c in cs])
            ax.scatter(x, y, s=6 + sz / 5, alpha=0.5,
                       c=["#c0562b" if name == "arcface" else "#2b6ca3"] * len(cs))
        ax.set_xlabel("# jumps (F1 drops)"); ax.set_ylabel("bank #modes (GMM-BIC)")
        ax.set_title(f"({'a' if name=='ce' else 'b'}) {name}: bank modes vs jumps")
        ax.grid(alpha=0.25)
    # (c) app-36 bank in 2D PCA colored by originating week
    ax = axes[2]
    os.environ["REPAIR_INF_DIR"] = ARC_DIR
    import importlib, few_shot_repair_loop as F; importlib.reload(F)
    P = np.load(PANEL, allow_pickle=True)
    wn = P["week_nums"]; R = P["R_corr"]; Nt = P["Ntrue"]
    row_of = {int(wn[i]): i for i in range(len(wn))}
    fw = [w for w in WEEKS if R[row_of[w], 36] > THR and Nt[row_of[w], 36] >= N_MIN]
    E, W = [], []
    for w in fw:
        emb, lab = F.load_week_embeddings(w)
        ci = np.where(lab == 36)[0]
        if len(ci) == 0:
            continue
        r = np.random.RandomState((36 * 1000 + w) % (2**31))
        sel = ci[r.choice(len(ci), min(K, len(ci)), replace=False)]
        E.append(emb[sel].astype(np.float64)); W.append(np.full(len(sel), w))
    if E:
        E = np.vstack(E); W = np.concatenate(W)
        Z = PCA(2, random_state=SEED).fit_transform(E)
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=W, cmap="viridis", s=30, edgecolor="k", linewidth=0.3)
        plt.colorbar(sc, ax=ax, label="originating week")
        for jw in jumpwks.get(36, []):
            ax.scatter([], [], label=f"jump wk {jw}")
    ax.set_title("(c) app-36 ArcFace bank (PCA-2), colored by week\nmodes = drift regimes")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.suptitle("Do multi-jump applications build polymodal label banks?", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=135); plt.close(fig)


if __name__ == "__main__":
    main()
