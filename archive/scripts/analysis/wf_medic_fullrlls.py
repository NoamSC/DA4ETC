#!/usr/bin/env python
"""
wf_medic_fullrlls (#31) -- FULL-RLLS MEDIC on WF-TemporalDrift.
================================================================================
Upgrades the WF "Ours" maintenance (wf_ours_repair.py: RLLS/BBSE-corrected
entropy-residual DETECTION + paid-bank cold LR head) with an explicit
CURRENT-DAY LABEL-PRIOR logit-adjustment (the CESNET MEDIC lever), estimated by
RLLS from the frozen model's target predictions + a day0/train source confusion
matrix.

The label-shift correction (labelprior_repair recipe): a cold LR head outputs
log-scores log p_c(x); to move from the head's implicit source prior pi_s(y) to a
target (current-day) prior pi_t(y),
    logit'_c = logit_c + log pi_t(c) - log pi_s(c),   argmax over head classes.
pi_s = empirical bank frequency (head fit with class_weight=None, matching the
CESNET estimator ladder). pi_t = RLLS estimate on the current day.

Three curves, same detector / same paid bank / same held-out eval rows:
  deployed   : frozen source head (no repair)          [wf_ours_repair "deployed"]
  ours_bbse  : BBSE-detect + cold LR head, NO prior corr [wf_ours_repair "ours"]
  ours_rlls  : RLLS-detect + cold LR head + RLLS current-day prior logit-adjust

Detector note: wf_ours_repair's r_corr uses BBSE (pinv of C^T) for the region
composition p_hat. We keep that recipe for `ours_bbse` (reproduction gate) and
switch the composition to RLLS for `ours_rlls`, so "full-RLLS" is RLLS in BOTH
the detector composition and the current-day prior.

Present-class macro-F1 mask matches wf_ours_repair: classes with >= N_MIN
current-day samples (buys held out of eval).

OUTPUT: results/critics/wf_medic_fullrlls.json
        figs/critics/fig_wf_medic_fullrlls.png  (x=days log scale, y=present macro-F1)

RUN (CPU-only, slurm cpu-killable NO gres)
  python scripts/analysis/wf_medic_fullrlls.py --run wf_day0_vanilla
  python scripts/analysis/wf_medic_fullrlls.py --run wf_day0_vanilla --smoke   # day14,day30
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression

# Reuse the exact WF constants + detector + bank helpers.
import wf_ours_repair as W  # noqa: E402

NUM_CLASSES = W.NUM_CLASSES
N_MIN = W.N_MIN
HEAD_CAP = W.HEAD_CAP
KVAL = W.KVAL
MIN_CURRENT = W.MIN_CURRENT
SEEDS = W.SEEDS
FWD = W.FWD
DAYS = W.DAYS


# --------------------------------------------------------------------------- #
# label-shift utilities (WF variant of labelprior_repair / medic_prior_estimators)
# --------------------------------------------------------------------------- #
def prior_from_counts(counts, eps=1.0):
    p = counts.astype(np.float64) + eps
    return p / p.sum()


def _full(prior_k, classes):
    v = np.zeros(NUM_CLASSES)
    v[classes] = np.clip(prior_k, 0, None)
    s = v.sum()
    if s <= 0:
        v[classes] = 1.0 / len(classes)
        return v
    return v / s


def rlls_prior(clf, Xval, yval, Xe, eps_reg=0.01):
    """RLLS (regularized BBSE, soft confusion) current-day label prior.
    C_soft[k,j] = E_val[p(pred=k|x) | true=j]; mu = mean target softmax.
    w = (C^T C + lam I)^-1 (C^T mu + lam 1); pi_t = clip(w,0) * pi_s_val."""
    classes = clf.classes_.astype(int)
    idx = {int(c): i for i, c in enumerate(classes)}
    K = len(classes)
    vp = clf.predict_proba(Xval)
    tp = clf.predict_proba(Xe)
    pv = np.zeros(K)
    for y in yval:
        if int(y) in idx:
            pv[idx[int(y)]] += 1
    pv = pv / max(pv.sum(), 1)
    mu = tp.mean(0)
    Csoft = np.zeros((K, K))
    for j in range(K):
        m = np.array([idx.get(int(y), -1) == j for y in yval])
        if m.sum() > 0:
            Csoft[:, j] = vp[m].mean(0)
    lam = eps_reg * np.trace(Csoft.T @ Csoft) / max(K, 1)
    try:
        w = np.linalg.solve(Csoft.T @ Csoft + lam * np.eye(K),
                            Csoft.T @ mu + lam * np.ones(K))
    except np.linalg.LinAlgError:
        w = np.ones(K)
    return _full(np.clip(w, 0, None) * pv, classes)


def bbse_prior(clf, Xval, yval, Xe, eps=1e-3):
    """Hard-BBSE current-day prior (labelprior_repair.bbse_target_prior recipe)."""
    classes = clf.classes_.astype(int)
    idx = {int(c): i for i, c in enumerate(classes)}
    nc = len(classes)
    pv = clf.predict(Xval)
    pt = clf.predict(Xe)
    C = np.zeros((nc, nc))
    for j_true, k_pred in zip(yval, pv):
        if int(j_true) in idx and int(k_pred) in idx:
            C[idx[int(k_pred)], idx[int(j_true)]] += 1
    col = C.sum(0, keepdims=True)
    col[col == 0] = 1.0
    C = C / col
    mu = np.zeros(nc)
    for k in pt:
        mu[idx[int(k)]] += 1
    mu = mu / max(mu.sum(), 1)
    pvp = np.zeros(nc)
    for j in yval:
        if int(j) in idx:
            pvp[idx[int(j)]] += 1
    pvp = pvp / max(pvp.sum(), 1)
    try:
        w = np.linalg.lstsq(C + eps * np.eye(nc), mu, rcond=None)[0]
    except np.linalg.LinAlgError:
        w = np.ones(nc)
    return _full(np.clip(w, 0, None) * pvp, classes)


def eval_with_prior(clf, X_eval, pi_t=None, pi_s=None):
    """argmax of adjusted log-scores; returns hard predictions (global class ids)."""
    S = clf.predict_log_proba(X_eval)
    classes = clf.classes_.astype(int)
    adj = np.zeros(len(classes))
    if pi_t is not None:
        adj = adj + np.log(np.clip(pi_t[classes], 1e-12, None))
    if pi_s is not None:
        adj = adj - np.log(np.clip(pi_s[classes], 1e-12, None))
    pred_local = np.argmax(S + adj[None, :], axis=1)
    return classes[pred_local]


# --------------------------------------------------------------------------- #
# RLLS-composition detector (full-RLLS variant of W.r_corr_scores)
# --------------------------------------------------------------------------- #
def r_corr_scores_rlls(pred, soft, C, ref_region_H, cell_H, eps_reg=0.01):
    """Same residual as W.r_corr_scores but the region composition p_hat comes
    from RLLS on the hard-prediction histogram instead of BBSE pinv(C^T)."""
    H = W.entropy_rows(soft)
    q = np.bincount(pred, minlength=NUM_CLASSES).astype(float)
    q /= max(q.sum(), 1)
    K = NUM_CLASSES
    lam = eps_reg * np.trace(C @ C.T) / K   # C[j,c]=P(pred=c|true=j); use C^T layout
    Cm = C.T                                 # Cm[c_pred, j_true] = P(pred=c|true=j)
    try:
        w = np.linalg.solve(Cm.T @ Cm + lam * np.eye(K),
                            Cm.T @ q + lam * np.ones(K))
    except np.linalg.LinAlgError:
        w = q.copy()
    p_hat = np.clip(w, 0, None)
    if p_hat.sum() > 0:
        p_hat /= p_hat.sum()
    r = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        m = pred == c
        n = m.sum()
        if n < W.N_MIN_REGION or np.isnan(ref_region_H[c]):
            continue
        obs = H[m].mean()
        mass = p_hat * C[:, c]
        valid = (mass > 0) & ~np.isnan(cell_H[:, c])
        if valid.sum() > 0 and mass[valid].sum() > 0:
            wv = mass[valid] / mass[valid].sum()
            r[c] = obs - float(np.dot(wv, cell_H[valid, c]))
        else:
            r[c] = obs - ref_region_H[c]
    return r


# --------------------------------------------------------------------------- #
# per-seed maintenance loop
# --------------------------------------------------------------------------- #
def run_seed(zc, ref, tau_bbse, tau_rlls, seed, fwd):
    C, C_T_pinv, ref_region_H, cell_H = ref
    rng = np.random.default_rng(seed)
    tr_true, _, _, tr_emb = zc["train"]
    bankX, bankY = W.bank_from(tr_true, tr_emb, HEAD_CAP, rng)

    # BBSE/RLLS validation reference: held-out train rows (labeled source),
    # capped per class to keep confusion estimation cheap + balanced.
    vm = np.zeros(len(tr_true), bool)
    for cc in np.unique(tr_true):
        ii = np.where(tr_true == cc)[0]
        take = ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]
        vm[take] = True
    Xval = tr_emb[vm].astype(np.float32)
    yval = tr_true[vm].astype(np.int64)

    # two independent paid banks (BBSE-detect vs RLLS-detect flag different sets)
    paidX_b, paidY_b = [], []
    paidX_r, paidY_r = [], []
    budget_b = budget_r = 0
    out = {}
    for s in fwd:
        true, pred, soft, emb = zc[s]

        # ----- ours_bbse arm: W's detector + LR head, NO prior correction -----
        r_b = W.r_corr_scores(pred, soft, C, C_T_pinv, ref_region_H, cell_H)
        flg_b = [c for c in range(NUM_CLASSES)
                 if np.isfinite(r_b[c]) and r_b[c] > tau_bbse]
        held_b = np.zeros(len(true), bool)
        for c in flg_b:
            idx = np.where(true == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(KVAL, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                paidX_b.append(emb[shots]); paidY_b.append(np.full(kc, c))
                held_b[shots] = True
                budget_b += kc
        if paidX_b:
            Xb = np.concatenate([bankX] + paidX_b)
            Yb = np.concatenate([bankY] + paidY_b)
        else:
            Xb, Yb = bankX, bankY
        clf_b = LogisticRegression(max_iter=200, C=1.0, class_weight="balanced",
                                   multi_class="multinomial", n_jobs=1).fit(Xb, Yb)
        em_b = emb[~held_b]; te_b = true[~held_b]; pe_b = pred[~held_b]
        ours_b_pred = clf_b.predict(em_b)

        # ----- ours_rlls arm: RLLS detector + LR(none) head + RLLS prior ------
        r_r = r_corr_scores_rlls(pred, soft, C, ref_region_H, cell_H)
        flg_r = [c for c in range(NUM_CLASSES)
                 if np.isfinite(r_r[c]) and r_r[c] > tau_rlls]
        held_r = np.zeros(len(true), bool)
        for c in flg_r:
            idx = np.where(true == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(KVAL, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                paidX_r.append(emb[shots]); paidY_r.append(np.full(kc, c))
                held_r[shots] = True
                budget_r += kc
        if paidX_r:
            Xr = np.concatenate([bankX] + paidX_r)
            Yr = np.concatenate([bankY] + paidY_r)
        else:
            Xr, Yr = bankX, bankY
        # none-head so the empirical bank prior is the correction basis (pi_s)
        clf_r = LogisticRegression(max_iter=200, C=1.0, class_weight=None,
                                   multi_class="multinomial", n_jobs=1).fit(Xr, Yr)
        pi_s = prior_from_counts(np.bincount(Yr, minlength=NUM_CLASSES), eps=1e-6)
        em_r = emb[~held_r]; te_r = true[~held_r]
        pi_t = rlls_prior(clf_r, Xval, yval, em_r)
        ours_r_pred = eval_with_prior(clf_r, em_r, pi_t=pi_t, pi_s=pi_s)

        # ----- present-class macro-F1 (mask per arm's own held-out eval rows) --
        present_b = np.array([np.sum(te_b == c) >= N_MIN for c in range(NUM_CLASSES)])
        present_r = np.array([np.sum(te_r == c) >= N_MIN for c in range(NUM_CLASSES)])
        f1_dep = W.per_class_f1(te_b, pe_b)
        f1_ob = W.per_class_f1(te_b, ours_b_pred)
        f1_or = W.per_class_f1(te_r, ours_r_pred)

        out[s] = dict(
            day=DAYS[s],
            deployed=float(np.nanmean(f1_dep[present_b])),
            ours_bbse=float(np.nanmean(f1_ob[present_b])),
            ours_rlls=float(np.nanmean(f1_or[present_r])),
            budget_bbse=int(budget_b), budget_rlls=int(budget_r),
            n_flagged_bbse=len(flg_b), n_flagged_rlls=len(flg_r),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="wf_day0_vanilla")
    ap.add_argument("--tau_z", type=float, default=2.0)
    ap.add_argument("--smoke", action="store_true", help="only day14,day30")
    ap.add_argument("--out", default="results/critics/wf_medic_fullrlls.json")
    ap.add_argument("--fig", default="figs/critics/fig_wf_medic_fullrlls.png")
    args = ap.parse_args()

    fwd = ["day14", "day30"] if args.smoke else FWD
    splits = ["train", "valid"] + fwd
    zc = {s: W.load(args.run, s) for s in splits}
    ref = W.build_reference(*zc["train"][:3])
    C, C_T_pinv, ref_region_H, cell_H = ref

    # tau for each detector from the day0/valid null (mean + z*std)
    r_valid_b = W.r_corr_scores(zc["valid"][1], zc["valid"][2], *ref)
    fb = r_valid_b[np.isfinite(r_valid_b)]
    tau_bbse = float(fb.mean() + args.tau_z * fb.std())
    r_valid_r = r_corr_scores_rlls(zc["valid"][1], zc["valid"][2], C, ref_region_H, cell_H)
    fr = r_valid_r[np.isfinite(r_valid_r)]
    tau_rlls = float(fr.mean() + args.tau_z * fr.std())
    print(f"tau_bbse={tau_bbse:.4f}  tau_rlls={tau_rlls:.4f}", flush=True)

    seed_outs = [run_seed(zc, ref, tau_bbse, tau_rlls, sd, fwd) for sd in SEEDS]
    merged = {}
    for s in fwd:
        merged[s] = dict(
            day=DAYS[s],
            deployed=float(np.mean([o[s]["deployed"] for o in seed_outs])),
            ours_bbse=float(np.mean([o[s]["ours_bbse"] for o in seed_outs])),
            ours_rlls=float(np.mean([o[s]["ours_rlls"] for o in seed_outs])),
            budget_bbse=int(np.mean([o[s]["budget_bbse"] for o in seed_outs])),
            budget_rlls=int(np.mean([o[s]["budget_rlls"] for o in seed_outs])),
            n_flagged_bbse=float(np.mean([o[s]["n_flagged_bbse"] for o in seed_outs])),
            n_flagged_rlls=float(np.mean([o[s]["n_flagged_rlls"] for o in seed_outs])),
        )
        m = merged[s]
        print(f"{s:7s} day={m['day']:>3} deployed={m['deployed']:.4f} "
              f"ours_bbse={m['ours_bbse']:.4f} ours_rlls={m['ours_rlls']:.4f} "
              f"budget_b={m['budget_bbse']} budget_r={m['budget_rlls']}", flush=True)

    out = dict(tau_bbse=tau_bbse, tau_rlls=tau_rlls, run=args.run,
               smoke=args.smoke, seeds=SEEDS, curve=merged)
    outp = _root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)
    print(f"saved {outp}", flush=True)

    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        days = [merged[s]["day"] for s in fwd]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(days, [merged[s]["deployed"] for s in fwd], "o-", color="#888",
                label="deployed (frozen)")
        ax.plot(days, [merged[s]["ours_bbse"] for s in fwd], "s-", color="#1f77b4",
                label="Ours: BBSE-detect + LR (no prior)")
        ax.plot(days, [merged[s]["ours_rlls"] for s in fwd], "^-", color="#d62728",
                label="Full-RLLS MEDIC (RLLS detect + LR + RLLS prior)")
        ax.set_xscale("log")
        ax.set_xticks(days); ax.set_xticklabels([str(d) for d in days])
        ax.set_xlabel("days since training (log scale)")
        ax.set_ylabel("present-class macro-F1")
        ax.set_title("WF-TemporalDrift: full-RLLS MEDIC maintenance")
        ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
        fig.tight_layout()
        figp = _root / args.fig
        figp.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figp, dpi=150)
        print(f"saved {figp}", flush=True)
    except Exception as e:
        print(f"[warn] figure skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
