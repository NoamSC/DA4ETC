"""WF TemporalDrift maintenance via OSR-detector-targeted repair (task 69).

For a frozen-inference run dir (CE = wf_day0_vanilla, ArcFace = wf_arcface_day0),
drive the SAME paid-bank LR repair as wf_ours_repair, but flag degraded classes
with OSR detectors (region-residual) instead of the BBSE entropy residual, and
compare to the deployed / BBSE-Ours / flat baselines.  One JSON per run dir; the
companion fig_wf_osr_maintenance.py overlays CE vs ArcFace.

Detectors (common to both backbones so the comparison is fair):
  msp      1 - max softmax                    (confidence)
  entropy  Shannon entropy of softmax
  maha     min tied-cov Mahalanobis dist to train class centroids   (feature)
  maxcos   1 - max cosine to train class means                      (feature)
Region-residual flag: per predicted-class region c (>= N_MIN_REGION rows),
residual(c) = mean_day_score(c) - day0_baseline(c); flag if residual > tau,
tau = tau_z * std_c(day0 baseline scores).  Repair = buy K shots for flagged
present classes, persist in a paid bank, refit LR (== wf_ours_repair mechanics).

Baselines: deployed (frozen), ours (BBSE r_corr flag + same repair), flat (buy K
for ALL present classes each day + same repair).
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression

import wf_ours_repair as W          # reuse helpers + constants

NUM_CLASSES = W.NUM_CLASSES
N_MIN = W.N_MIN
N_MIN_REGION = W.N_MIN_REGION
HEAD_CAP = W.HEAD_CAP
KVAL = W.KVAL
MIN_CURRENT = W.MIN_CURRENT
FWD = W.FWD
DAYS = W.DAYS
SEEDS = W.SEEDS


# --------------------------------------------------------------------------- #
# per-flow OSR scores (higher = more anomalous / OOD)
# --------------------------------------------------------------------------- #
def _class_centroids(emb, true, shrink=0.1):
    D = emb.shape[1]
    means = np.full((NUM_CLASSES, D), np.nan)
    acc = np.zeros((D, D)); ntot = 0; ncov = 0
    for c in range(NUM_CLASSES):
        Xc = emb[true == c]
        if len(Xc) == 0:
            continue
        means[c] = Xc.mean(0)
        if len(Xc) >= 2:
            Xd = Xc - means[c]; acc += Xd.T @ Xd; ntot += len(Xc); ncov += 1
    cov = acc / max(ntot - ncov, 1)
    cov = (1 - shrink) * cov + shrink * np.eye(D) * np.trace(cov) / D
    prec = np.linalg.pinv(cov)
    valid = ~np.isnan(means[:, 0])
    return means, prec, valid


def _maha_scores(emb, means, prec, valid):
    # per-class loop: cap memory at [N,D] (no [N,Cv,D] 3-D intermediate).
    idx = np.where(valid)[0]
    dmin = np.full(len(emb), np.inf)
    for c in idx:
        diff = emb - means[c]                         # [N, D]
        d = np.einsum('nd,de,ne->n', diff, prec, diff)
        np.minimum(dmin, d, out=dmin)
    return dmin                                       # min distance = OSR score


def _maxcos_scores(emb, means, valid):
    idx = np.where(valid)[0]
    M = means[idx]
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    En = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    return 1.0 - (En @ Mn.T).max(1)


_SCORE_CACHE = {}   # (method, id(emb)) -> scores; scores are seed-independent, so
                    # this removes the redundant recompute across the SEEDS loop.


def per_flow_scores(method, soft, emb, feat_ref):
    key = (method, id(emb))
    if key in _SCORE_CACHE:
        return _SCORE_CACHE[key]
    if method == 'msp':
        sc = 1.0 - soft.max(1)
    elif method == 'entropy':
        sc = W.entropy_rows(soft)
    elif method == 'maha':
        means, prec, valid = feat_ref
        sc = _maha_scores(emb, means, prec, valid)
    elif method == 'maxcos':
        means, _, valid = feat_ref
        sc = _maxcos_scores(emb, means, valid)
    else:
        raise ValueError(method)
    _SCORE_CACHE[key] = sc
    return sc


def region_baseline(pred, score):
    """day-0 mean OSR score per predicted-class region."""
    base = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        m = pred == c
        if m.sum() >= N_MIN_REGION:
            base[c] = score[m].mean()
    return base


def osr_flag(pred, score, base, tau):
    flagged = []
    for c in range(NUM_CLASSES):
        m = pred == c
        if m.sum() < N_MIN_REGION or np.isnan(base[c]):
            continue
        if score[m].mean() - base[c] > tau:
            flagged.append(c)
    return flagged


# --------------------------------------------------------------------------- #
# one repair pass given a per-day flag function
# --------------------------------------------------------------------------- #
def repair_curve(zc, flag_fn, seed):
    rng = np.random.default_rng(seed)
    tr_true, _, _, tr_emb = zc['train']
    bankX, bankY = W.bank_from(tr_true, tr_emb, HEAD_CAP, rng)
    paidX, paidY = [], []
    budget = 0
    out = {}
    for s in FWD:
        true, pred, soft, emb = zc[s]
        flagged = flag_fn(s, true, pred, soft, emb)
        held = np.zeros(len(true), bool)
        for c in flagged:
            idx = np.where(true == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(KVAL, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                paidX.append(emb[shots]); paidY.append(np.full(kc, c)); held[shots] = True
                budget += kc
        if paidX:
            X = np.concatenate([bankX] + paidX); Y = np.concatenate([bankY] + paidY)
        else:
            X, Y = bankX, bankY
        clf = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced',
                                 multi_class='multinomial', n_jobs=-1).fit(X, Y)
        ev = ~held
        te, pe, em = true[ev], pred[ev], emb[ev]
        present = np.array([np.sum(te == c) >= N_MIN for c in range(NUM_CLASSES)])
        f1_dep = W.per_class_f1(te, pe)
        f1_rep = W.per_class_f1(te, clf.predict(em))
        out[s] = dict(day=DAYS[s],
                      deployed=float(np.nanmean(f1_dep[present])),
                      repaired=float(np.nanmean(f1_rep[present])),
                      budget=int(budget), n_flagged=len(flagged))
    return out


def avg_over_seeds(zc, flag_fn):
    outs = [repair_curve(zc, flag_fn, sd) for sd in SEEDS]
    merged = {}
    for s in FWD:
        merged[s] = dict(day=DAYS[s],
                         deployed=float(np.mean([o[s]['deployed'] for o in outs])),
                         repaired=float(np.mean([o[s]['repaired'] for o in outs])),
                         budget=float(np.mean([o[s]['budget'] for o in outs])),
                         n_flagged=float(np.mean([o[s]['n_flagged'] for o in outs])))
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='inference run dir (wf_day0_vanilla | wf_arcface_day0)')
    ap.add_argument('--backbone', required=True, choices=['ce', 'arcface'])
    ap.add_argument('--tau_z', type=float, default=2.0)
    ap.add_argument('--methods', default='msp,entropy,maha,maxcos')
    ap.add_argument('--out', default=None)
    ap.add_argument('--K', type=int, default=None,
                    help="shots per flagged website (default None keeps W.KVAL=10; "
                         "set 5 to match the paper's CESNET operating point).")
    args = ap.parse_args()

    if args.K is not None:
        global KVAL
        KVAL = args.K
        print(f"[cfg] KVAL overridden to {KVAL}", flush=True)

    zc = {s: W.load(args.run, s) for s in ['train', 'valid'] + FWD}
    # feature reference (train centroids) for maha/maxcos
    tr_true, _, _, tr_emb = zc['train']
    feat_ref = _class_centroids(tr_emb, tr_true)

    # OSR day-0 baselines (from valid=day0) + tau per method
    v_true, v_pred, v_soft, v_emb = zc['valid']
    methods = [m.strip() for m in args.methods.split(',')]
    osr_ref = {}
    for m in methods:
        sc = per_flow_scores(m, v_soft, v_emb, feat_ref)
        base = region_baseline(v_pred, sc)
        finite = base[np.isfinite(base)]
        tau = float(args.tau_z * finite.std())
        osr_ref[m] = (base, tau)
        print(f"[{args.backbone}] {m}: tau={tau:.4f}", flush=True)

    curves = {}

    # OSR-targeted arms
    for m in methods:
        base, tau = osr_ref[m]
        def flag_fn(s, true, pred, soft, emb, _m=m, _base=base, _tau=tau):
            sc = per_flow_scores(_m, soft, emb, feat_ref)
            return osr_flag(pred, sc, _base, _tau)
        curves[f'osr_{m}'] = avg_over_seeds(zc, flag_fn)

    # BBSE "ours" arm (reuse r_corr)
    ref = W.build_reference(*zc['train'][:3])
    r_valid = W.r_corr_scores(zc['valid'][1], zc['valid'][2], *ref)
    fin = r_valid[np.isfinite(r_valid)]
    tau_bbse = float(fin.mean() + 2.0 * fin.std())
    def flag_bbse(s, true, pred, soft, emb):
        r = W.r_corr_scores(pred, soft, *ref)
        return [c for c in range(NUM_CLASSES) if np.isfinite(r[c]) and r[c] > tau_bbse]
    curves['ours_bbse'] = avg_over_seeds(zc, flag_bbse)

    # flat arm: buy K for ALL present classes each day
    def flag_flat(s, true, pred, soft, emb):
        return [c for c in range(NUM_CLASSES) if np.sum(true == c) >= MIN_CURRENT]
    curves['flat'] = avg_over_seeds(zc, flag_flat)

    out = dict(backbone=args.backbone, run=args.run, tau_z=args.tau_z,
               methods=methods, days=[DAYS[s] for s in FWD],
               deployed=[curves['ours_bbse'][s]['deployed'] for s in FWD],
               curves={k: {s: v[s] for s in FWD} for k, v in curves.items()})
    outp = _root / (args.out or f'results/critics/wf_osr_maintenance_{args.backbone}.json')
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    print(f"\n==== WF OSR maintenance [{args.backbone}] present-class macro-F1 (repaired) ====")
    hdr = "day    " + "".join(f"{k:>14s}" for k in list(curves))
    print(hdr)
    for s in FWD:
        row = f"{DAYS[s]:<7d}" + "".join(f"{curves[k][s]['repaired']:>14.4f}" for k in curves)
        print(row)
    print(f"deployed: " + " ".join(f"{DAYS[s]}:{curves['ours_bbse'][s]['deployed']:.4f}" for s in FWD))
    print(f"[json] -> {outp}")


if __name__ == '__main__':
    main()
