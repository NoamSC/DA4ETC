#!/usr/bin/env python
"""PARTITION QUALITY: does the ArcFace embedder produce a BETTER-PARTITIONED
source-week (Week-16) representation than the original cross-entropy (CE)
embedder?

This is NOT the collision-depth-of-drifted-flows question (already answered).
It asks a cleaner, upstream question: on the SOURCE week itself, are the 180
applications more linearly separable / do they sit in more "open space"
(wider inter-application margins) in the ArcFace embedding than in the CE
embedding?  A cleaner partition is what would make downstream repair /
re-assignment easier.

Method
------
Paired, apples-to-apples comparison on the SAME set of source-week flows:

  * CE embedder :  results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-16.npz
  * ArcFace     :  results/inference_auditfix/week_16_arcface_bs64/WEEK-2022-16.npz

Both npz store a ~10% embedding subsample (`embeddings`, 600-dim) indexed into
`true_labels` by `embedding_indices`.  We INTERSECT the two files'
embedding_indices so identical flows are compared in both spaces.  (In practice
the ArcFace inference reused the CE subsample, so the intersection is the full
35,416 flows -- reported explicitly.)

For every application c with >= N_MIN positives in the common set we fit a
one-vs-all classifier and score how well c is separated from the rest:

  1. Linear SVM   (LinearSVC, class_weight='balanced'), StratifiedKFold(5),
     out-of-fold ROC-AUC from decision_function + balanced-accuracy.  <-- THE number.
  2. RBF SVM      (SVC rbf, class_weight='balanced'), same 5-fold, AUROC from
     decision_function.  Negatives subsampled to <= RBF_NEG_CAP per fold for speed.
  3. Geometry, honouring each space's native geometry:
       - ArcFace rows are L2-normalized -> unit-sphere / COSINE distance.
       - CE rows used raw            -> EUCLIDEAN distance.
     Per-app: silhouette contribution, and separation ratio =
       (distance to nearest OTHER-class centroid) / (mean intra-class radius).
     Overall: silhouette_score and Davies-Bouldin index for each space.

Features are standardized (StandardScaler) INSIDE each CV fold (fit on train
only) for both spaces so the linear-separability comparison is fair.

Incremental-safe writes: JSON is dumped after the linear+geometry pass AND
again after the RBF pass, so an RBF timeout still leaves a usable linear result
(same habit as other scripts/analysis tools).

Usage
  python scripts/analysis/partition_quality_svm.py \
      --out_json results/critics/partition_quality.json \
      --out_md   results/critics/partition_quality.md \
      --out_fig  figs/critics/fig_partition_quality.png
"""
import os
import sys
import json
import argparse
import warnings

import numpy as np

# ---- sys.path bootstrap (repo root + scripts/*) -----------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sklearn.svm import LinearSVC, SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")

CE_NPZ = "results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-16.npz"
AF_NPZ = "results/inference_auditfix/week_16_arcface_bs64/WEEK-2022-16.npz"

N_MIN = 15            # min positives per app to qualify
N_SPLITS = 5          # StratifiedKFold folds
RBF_NEG_CAP = 2000    # per-fold negative cap for the RBF SVM
SEED = 42


# ---------------------------------------------------------------------------
def load_common(ce_path, af_path):
    """Load both npz, intersect embedding_indices, return paired matrices."""
    ce = np.load(ce_path)
    af = np.load(af_path)
    assert np.array_equal(ce["true_labels"], af["true_labels"]), "true_labels differ"

    ci, ai = ce["embedding_indices"], af["embedding_indices"]
    common = np.intersect1d(ci, ai)

    ce_pos = {idx: r for r, idx in enumerate(ci)}
    af_pos = {idx: r for r, idx in enumerate(ai)}
    ce_rows = np.array([ce_pos[i] for i in common])
    af_rows = np.array([af_pos[i] for i in common])

    X_ce = ce["embeddings"][ce_rows].astype(np.float64)
    X_af = af["embeddings"][af_rows].astype(np.float64)
    y = ce["true_labels"][common].astype(int)
    return X_ce, X_af, y, len(common), len(ci), len(ai)


def pca_reduce(X_ce, X_af, dim, seed=SEED):
    """Per-space PCA to `dim` components. Fit on that space's full common set
    (unsupervised -> no label leakage; applied identically to both spaces so the
    ArcFace-vs-CE comparison stays fair). Standardize before PCA so no single
    high-variance axis dominates. Returns reduced matrices + explained-variance."""
    def _one(X):
        Xs = StandardScaler().fit_transform(X)
        d = min(dim, Xs.shape[1], Xs.shape[0])
        p = PCA(n_components=d, random_state=seed)
        Xr = p.fit_transform(Xs)
        return Xr.astype(np.float64), float(p.explained_variance_ratio_.sum())
    Xce_r, ev_ce = _one(X_ce)
    Xaf_r, ev_af = _one(X_af)
    return Xce_r, Xaf_r, ev_ce, ev_af


def qualifying_apps(y, n_min=N_MIN):
    labs, cnts = np.unique(y, return_counts=True)
    present = labs.tolist()
    qual = [int(l) for l, c in zip(labs, cnts) if c >= n_min]
    return present, sorted(qual)


# --------- linear + RBF one-vs-all AUROC -----------------------------------
def _oof_auroc(clf_factory, X, y_bin, neg_cap=None, rng=None):
    """Out-of-fold ROC-AUC + balanced-accuracy for one-vs-all via decision_function.

    StandardScaler is fit inside each fold (train only). If neg_cap is given,
    negatives in the *training* fold are subsampled to neg_cap (test fold
    untouched, so AUROC stays on the full held-out set)."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    scores = np.full(len(y_bin), np.nan)
    for tr, te in skf.split(X, y_bin):
        ytr = y_bin[tr]
        tr_idx = tr
        if neg_cap is not None:
            pos = tr[ytr == 1]
            neg = tr[ytr == 0]
            if len(neg) > neg_cap:
                neg = rng.choice(neg, size=neg_cap, replace=False)
            tr_idx = np.concatenate([pos, neg])
            rng.shuffle(tr_idx)
        clf = clf_factory()
        clf.fit(X[tr_idx], y_bin[tr_idx])
        scores[te] = clf.decision_function(X[te])
    auroc = roc_auc_score(y_bin, scores)
    bacc = balanced_accuracy_score(y_bin, (scores > 0).astype(int))
    return float(auroc), float(bacc)


def linear_pass(X, y, apps):
    factory = lambda: make_pipeline(
        StandardScaler(),
        LinearSVC(class_weight="balanced", dual="auto", max_iter=5000, random_state=SEED),
    )
    out = {}
    for c in apps:
        yb = (y == c).astype(int)
        auroc, bacc = _oof_auroc(factory, X, yb)
        out[c] = {"auroc": auroc, "bacc": bacc, "n_pos": int(yb.sum())}
    return out


def rbf_pass(X, y, apps):
    rng = np.random.default_rng(SEED)
    factory = lambda: make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=SEED),
    )
    out = {}
    for c in apps:
        yb = (y == c).astype(int)
        auroc, bacc = _oof_auroc(factory, X, yb, neg_cap=RBF_NEG_CAP, rng=rng)
        out[c] = {"auroc": auroc, "bacc": bacc, "n_pos": int(yb.sum())}
    return out


# --------- geometry --------------------------------------------------------
def geometry_pass(X, y, apps, metric):
    """Per-app silhouette contribution + separation ratio, plus overall
    silhouette and Davies-Bouldin. metric in {'euclidean','cosine'}.
    For cosine, rows are L2-normalized (already appropriate for centroids)."""
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        Xg = X / norms
    else:
        Xg = X

    # overall metrics restricted to qualifying apps (stable, avoids singletons)
    mask = np.isin(y, apps)
    Xm, ym = Xg[mask], y[mask]
    try:
        sil_overall = float(silhouette_score(Xm, ym, metric=metric))
    except Exception:
        sil_overall = float("nan")
    # Davies-Bouldin only defined for euclidean; for cosine on unit sphere,
    # euclidean on normalized vecs is monotone with cosine, so use that.
    try:
        db_overall = float(davies_bouldin_score(Xm, ym))
    except Exception:
        db_overall = float("nan")

    # per-app silhouette contribution (mean silhouette_samples for that app)
    try:
        sil_samp = silhouette_samples(Xm, ym, metric=metric)
    except Exception:
        sil_samp = np.full(len(ym), np.nan)

    # centroids for separation ratio
    centroids = {}
    radii = {}
    for c in apps:
        Xc = Xg[y == c]
        cen = Xc.mean(axis=0)
        centroids[c] = cen
        if metric == "cosine":
            cn = cen / (np.linalg.norm(cen) or 1.0)
            xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
            radii[c] = float(np.mean(1.0 - xn @ cn))  # mean cosine distance to centroid
        else:
            radii[c] = float(np.mean(np.linalg.norm(Xc - cen, axis=1)))

    cen_mat = np.stack([centroids[c] for c in apps])
    if metric == "cosine":
        cn = cen_mat / (np.linalg.norm(cen_mat, axis=1, keepdims=True) + 1e-12)
        D = 1.0 - cn @ cn.T
    else:
        diff = cen_mat[:, None, :] - cen_mat[None, :, :]
        D = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(D, np.inf)

    out = {}
    for i, c in enumerate(apps):
        nearest = float(np.min(D[i]))
        r = radii[c] if radii[c] > 1e-12 else 1e-12
        sep = nearest / r
        app_sil = float(np.mean(sil_samp[ym == c])) if np.any(ym == c) else float("nan")
        out[c] = {"silhouette": app_sil, "sep_ratio": float(sep),
                  "intra_radius": radii[c], "nearest_centroid_dist": nearest}
    return out, sil_overall, db_overall


# --------- summary stats ---------------------------------------------------
def _quart(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {}
    return {"mean": float(np.mean(v)), "median": float(np.median(v)),
            "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
            "min": float(np.min(v)), "max": float(np.max(v)), "n": int(len(v))}


def paired_summary(ce_d, af_d, apps, key, weights=None):
    ce_v = np.array([ce_d[c][key] for c in apps], dtype=float)
    af_v = np.array([af_d[c][key] for c in apps], dtype=float)
    good = np.isfinite(ce_v) & np.isfinite(af_v)
    ce_v, af_v = ce_v[good], af_v[good]
    w = None
    if weights is not None:
        w = np.array([weights[c] for c in apps], dtype=float)[good]
    res = {
        "ce": _quart(ce_v), "arcface": _quart(af_v),
        "arcface_beats_ce": int(np.sum(af_v > ce_v)),
        "ce_beats_arcface": int(np.sum(ce_v > af_v)),
        "ties": int(np.sum(af_v == ce_v)),
        "n_paired": int(len(ce_v)),
        "mean_delta_arcface_minus_ce": float(np.mean(af_v - ce_v)),
    }
    if w is not None and w.sum() > 0:
        res["ce_support_weighted_mean"] = float(np.average(ce_v, weights=w))
        res["arcface_support_weighted_mean"] = float(np.average(af_v, weights=w))
    # Wilcoxon paired
    try:
        if np.any(af_v != ce_v):
            stat, p = wilcoxon(af_v, ce_v)
            res["wilcoxon_stat"] = float(stat)
            res["wilcoxon_p"] = float(p)
    except Exception:
        pass
    return res


def dump_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# --------- markdown + figure ----------------------------------------------
def write_md(path, R):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    L = R["linear"]
    lines = []
    lines.append("# Partition quality: ArcFace vs CE embedder (source Week-16)\n")
    _pd = R.get("pca_dim", 600)
    if _pd != 600:
        lines.append(f"- **Embedding dim: PCA-{_pd}** (per-space; explained var "
                     f"CE {R.get('pca_explained_var_ce', float('nan')):.3f} / "
                     f"ArcFace {R.get('pca_explained_var_af', float('nan')):.3f})")
    else:
        lines.append(f"- **Embedding dim: full 600**")
    lines.append(f"- Common flows compared (intersection of embedding_indices): "
                 f"**{R['n_common']}** (CE subsample {R['n_ce_sub']}, ArcFace {R['n_af_sub']})")
    lines.append(f"- Applications present in common set: {R['n_present']}; "
                 f"qualifying (>= {N_MIN} positives): **{R['n_qualifying']}** "
                 f"(coverage {R['coverage']:.3f})\n")

    def blk(name, s, fmt="{:.4f}"):
        out = [f"### {name}\n", "| space | mean | median | q25 | q75 |",
               "|---|---|---|---|---|"]
        for sp in ("ce", "arcface"):
            d = s[sp]
            out.append(f"| {sp} | {fmt.format(d['mean'])} | {fmt.format(d['median'])} | "
                       f"{fmt.format(d['q25'])} | {fmt.format(d['q75'])} |")
        out.append("")
        out.append(f"- ArcFace beats CE in **{s['arcface_beats_ce']}/{s['n_paired']}** apps "
                   f"(CE beats ArcFace {s['ce_beats_arcface']}, ties {s['ties']})")
        out.append(f"- mean delta (ArcFace - CE): {s['mean_delta_arcface_minus_ce']:+.4f}")
        if "arcface_support_weighted_mean" in s:
            out.append(f"- support-weighted mean: CE {s['ce_support_weighted_mean']:.4f} "
                       f"vs ArcFace {s['arcface_support_weighted_mean']:.4f}")
        if "wilcoxon_p" in s:
            out.append(f"- Wilcoxon signed-rank p = {s['wilcoxon_p']:.3e} "
                       f"(stat {s['wilcoxon_stat']:.1f})")
        out.append("")
        return out

    lines += blk("Linear one-vs-all SVM AUROC (THE number)", L)
    if R.get("rbf_summary"):
        lines += blk("RBF one-vs-all SVM AUROC", R["rbf_summary"])
    lines += blk("Separation ratio (nearest other-centroid / intra radius)",
                 R["sep_summary"], fmt="{:.3f}")
    lines += blk("Per-app silhouette", R["sil_summary"], fmt="{:.4f}")

    lines.append("### Overall geometry\n")
    lines.append("| space | silhouette | Davies-Bouldin (lower=better) |")
    lines.append("|---|---|---|")
    lines.append(f"| CE (euclidean) | {R['ce_overall_sil']:.4f} | {R['ce_overall_db']:.3f} |")
    lines.append(f"| ArcFace (cosine) | {R['af_overall_sil']:.4f} | {R['af_overall_db']:.3f} |")
    lines.append("")
    lines.append("## Verdict\n")
    lines.append(R["verdict"])
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def make_fig(path, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(path), exist_ok=True)
    has_rbf = R.get("rbf") is not None
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (a) paired scatter, linear AUROC
    apps = R["apps"]
    ce_lin = np.array([R["linear_per_app"]["ce"][str(c)]["auroc"] for c in apps])
    af_lin = np.array([R["linear_per_app"]["arcface"][str(c)]["auroc"] for c in apps])
    ax = axes[0]
    ax.scatter(ce_lin, af_lin, s=14, alpha=0.6, color="#3366cc")
    lo = min(ce_lin.min(), af_lin.min(), 0.5)
    ax.plot([lo, 1.0], [lo, 1.0], "k--", lw=1)
    ax.set_xlabel("CE one-vs-all linear AUROC")
    ax.set_ylabel("ArcFace one-vs-all linear AUROC")
    win = int(np.sum(af_lin > ce_lin))
    ax.set_title(f"(a) Per-app linear separability\nArcFace>CE in {win}/{len(apps)}")
    ax.set_aspect("equal", adjustable="box")

    # (b) violin/box of AUROC distributions
    ax = axes[1]
    data = [ce_lin, af_lin]
    labels = ["CE\nlinear", "ArcFace\nlinear"]
    positions = [1, 2]
    if has_rbf:
        ce_rbf = np.array([R["rbf_per_app"]["ce"][str(c)]["auroc"] for c in apps])
        af_rbf = np.array([R["rbf_per_app"]["arcface"][str(c)]["auroc"] for c in apps])
        data += [ce_rbf, af_rbf]
        labels += ["CE\nRBF", "ArcFace\nRBF"]
        positions += [3.5, 4.5]
    parts = ax.violinplot(data, positions=positions, showmedians=True, widths=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("one-vs-all AUROC")
    ax.set_title("(b) AUROC distribution")

    # (c) separation ratio & silhouette bars
    ax = axes[2]
    sep = R["sep_summary"]
    sil = R["sil_summary"]
    cats = ["sep-ratio\n(median)", "silhouette\n(median)"]
    ce_vals = [sep["ce"]["median"], sil["ce"]["median"]]
    af_vals = [sep["arcface"]["median"], sil["arcface"]["median"]]
    x = np.arange(len(cats))
    ax.bar(x - 0.2, ce_vals, 0.4, label="CE", color="#888888")
    ax.bar(x + 0.2, af_vals, 0.4, label="ArcFace", color="#cc6633")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.axhline(0, color="k", lw=0.5)
    ax.legend()
    ax.set_title("(c) Geometry (higher=better separation)")

    _pd = R.get("pca_dim", 600)
    fig.suptitle(f"Source-week (W16) partition quality: ArcFace vs CE embedder "
                 f"(dim={_pd})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def build_verdict(R):
    L = R["linear"]
    sep = R["sep_summary"]
    d = L["mean_delta_arcface_minus_ce"]
    win = L["arcface_beats_ce"]
    n = L["n_paired"]
    frac = win / n if n else 0.0
    p = L.get("wilcoxon_p", float("nan"))
    if d > 0.005 and frac > 0.5:
        head = ("ArcFace partitions the source week BETTER than CE: it produces "
                "higher one-vs-all linear AUROC for a majority of applications.")
    elif d < -0.005 and frac < 0.5:
        head = ("ArcFace partitions the source week WORSE than CE: CE yields "
                "higher one-vs-all linear AUROC for a majority of applications.")
    else:
        head = ("ArcFace partitions the source week ABOUT THE SAME as CE: the "
                "one-vs-all linear AUROC difference is negligible.")
    geo = ("consistent with" if (sep["mean_delta_arcface_minus_ce"] > 0) == (d > 0)
           else "in tension with")
    return (f"{head} Mean linear AUROC delta (ArcFace - CE) = {d:+.4f}; ArcFace wins "
            f"{win}/{n} apps (Wilcoxon p={p:.2e}). The separation-ratio geometry "
            f"(ArcFace-CE delta {sep['mean_delta_arcface_minus_ce']:+.3f}, ArcFace wins "
            f"{sep['arcface_beats_ce']}/{sep['n_paired']}) is {geo} the SVM result. "
            f"Overall silhouette CE {R['ce_overall_sil']:.3f} vs ArcFace {R['af_overall_sil']:.3f}; "
            f"Davies-Bouldin CE {R['ce_overall_db']:.2f} vs ArcFace {R['af_overall_db']:.2f} "
            f"(lower is better).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce_npz", default=CE_NPZ)
    ap.add_argument("--af_npz", default=AF_NPZ)
    ap.add_argument("--out_json", default="results/critics/partition_quality.json")
    ap.add_argument("--out_md", default="results/critics/partition_quality.md")
    ap.add_argument("--out_fig", default="figs/critics/fig_partition_quality.png")
    ap.add_argument("--n_min", type=int, default=N_MIN)
    ap.add_argument("--pca_dim", type=int, default=0,
                    help="0 = full 600-dim; >0 = per-space PCA to this many dims "
                         "(tests whether 600-d is over-parameterized for 180 apps)")
    ap.add_argument("--skip_rbf", action="store_true")
    args = ap.parse_args()

    print("[load] intersecting embedding subsamples ...", flush=True)
    X_ce, X_af, y, n_common, n_ce, n_af = load_common(args.ce_npz, args.af_npz)

    pca_dim = args.pca_dim
    ev_ce = ev_af = 1.0
    if pca_dim and pca_dim > 0:
        print(f"[pca] reducing both spaces 600 -> {pca_dim} dims ...", flush=True)
        X_ce, X_af, ev_ce, ev_af = pca_reduce(X_ce, X_af, pca_dim)
        print(f"[pca] explained variance: CE {ev_ce:.3f} ArcFace {ev_af:.3f}", flush=True)

    present, apps = qualifying_apps(y, args.n_min)
    print(f"[load] common flows={n_common} present_apps={len(present)} "
          f"qualifying(>= {args.n_min})={len(apps)}", flush=True)

    support = {c: int(np.sum(y == c)) for c in apps}

    print("[linear] one-vs-all LinearSVC 5-fold ...", flush=True)
    ce_lin = linear_pass(X_ce, y, apps)
    af_lin = linear_pass(X_af, y, apps)

    print("[geometry] silhouette / separation ratio ...", flush=True)
    ce_geo, ce_sil, ce_db = geometry_pass(X_ce, y, apps, metric="euclidean")
    af_geo, af_sil, af_db = geometry_pass(X_af, y, apps, metric="cosine")

    R = {
        "pca_dim": pca_dim if pca_dim else 600,
        "pca_explained_var_ce": ev_ce, "pca_explained_var_af": ev_af,
        "n_common": n_common, "n_ce_sub": n_ce, "n_af_sub": n_af,
        "n_present": len(present), "n_qualifying": len(apps),
        "coverage": len(apps) / max(len(present), 1),
        "n_min": args.n_min, "apps": apps,
        "rbf_neg_cap": RBF_NEG_CAP, "n_splits": N_SPLITS,
        "linear_per_app": {"ce": {str(c): ce_lin[c] for c in apps},
                           "arcface": {str(c): af_lin[c] for c in apps}},
        "geom_per_app": {"ce": {str(c): ce_geo[c] for c in apps},
                         "arcface": {str(c): af_geo[c] for c in apps}},
        "ce_overall_sil": ce_sil, "af_overall_sil": af_sil,
        "ce_overall_db": ce_db, "af_overall_db": af_db,
    }
    R["linear"] = paired_summary(ce_lin, af_lin, apps, "auroc", weights=support)
    R["linear_bacc"] = paired_summary(ce_lin, af_lin, apps, "bacc", weights=support)
    R["sep_summary"] = paired_summary(ce_geo, af_geo, apps, "sep_ratio", weights=support)
    R["sil_summary"] = paired_summary(ce_geo, af_geo, apps, "silhouette", weights=support)
    R["rbf"] = None
    R["verdict"] = build_verdict(R)

    # ---- incremental dump #1: linear + geometry safe even if RBF times out ----
    dump_json(args.out_json, R)
    write_md(args.out_md, R)
    print(f"[write] linear+geometry JSON/MD written to {args.out_json}", flush=True)

    if not args.skip_rbf:
        print("[rbf] one-vs-all RBF SVM 5-fold (neg cap %d) ..." % RBF_NEG_CAP, flush=True)
        ce_rbf = rbf_pass(X_ce, y, apps)
        af_rbf = rbf_pass(X_af, y, apps)
        R["rbf"] = True
        R["rbf_per_app"] = {"ce": {str(c): ce_rbf[c] for c in apps},
                            "arcface": {str(c): af_rbf[c] for c in apps}}
        R["rbf_summary"] = paired_summary(ce_rbf, af_rbf, apps, "auroc", weights=support)
        R["verdict"] = build_verdict(R)
        dump_json(args.out_json, R)
        write_md(args.out_md, R)
        print("[write] RBF results appended", flush=True)

    make_fig(args.out_fig, R)
    print(f"[write] figure -> {args.out_fig}", flush=True)
    print("[verdict] " + R["verdict"], flush=True)


if __name__ == "__main__":
    main()
